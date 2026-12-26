"""Native Gemini Files + generateContent adapter, with no SDK or hidden retries.

REST contracts: https://ai.google.dev/api/generate-content and
https://ai.google.dev/api/files. File references never leave this adapter.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx
from jsonschema import exceptions as schema_errors
from jsonschema.validators import validator_for
from referencing import Registry, Resource
from referencing.exceptions import CannotDetermineSpecification, Unresolvable
from referencing.jsonschema import DRAFT202012

from auto_clip.config import GeminiOptions, ModelProfile, ProviderConnection, validate_role
from auto_clip.models import MediaRef
from auto_clip.providers.base import (
    CallContext,
    CallEvent,
    CallResult,
    ModelRequest,
    ProviderError,
    Usage,
    reported_count,
)
from auto_clip.providers.http import ProviderHTTP
from auto_clip.providers.structured import validate_output


def _usage(body: dict) -> Usage:
    usage = body.get("usageMetadata")
    if not isinstance(usage, dict):
        return Usage()
    return Usage(
        input_tokens=reported_count(usage.get("promptTokenCount")),
        output_tokens=reported_count(usage.get("candidatesTokenCount")),
        cached_input_tokens=reported_count(usage.get("cachedContentTokenCount")),
        reasoning_tokens=reported_count(usage.get("thoughtsTokenCount")),
    )


@dataclass
class _Upload:
    name: str
    uri: str
    expires_at: datetime
    active: bool = False


class GeminiBackend:
    """Each call sends a single fresh user content; no conversation state is retained.

    Files are deleted in ``finally``. A failed DELETE may leave a reusable handle
    in a small TTL cache; an entry is removed while in use so concurrent calls
    cannot delete one another's files. Google also expires uploads after 48h.
    """

    def __init__(self, connection: ProviderConnection, *, http: ProviderHTTP | None = None):
        self.connection = connection
        self.http = http or ProviderHTTP(connection)
        self._uploads: dict[tuple[str, ...], _Upload] = {}

    def _error(
        self,
        context: CallContext,
        message: str,
        *,
        code: str = "provider_unavailable",
        retryable: bool = False,
    ) -> ProviderError:
        return ProviderError(message, stage=context.role, code=code, retryable=retryable)

    def _url(self, path: str) -> str:
        return f"{self.connection.base_url}/{path}"

    def _trusted_url(self, url: Any) -> bool:
        if not isinstance(url, str):
            return False
        try:
            actual, expected = urlsplit(url), urlsplit(self.connection.base_url)
            return (
                actual.scheme == expected.scheme == "https"
                and actual.hostname == expected.hostname
                and (actual.port or 443) == (expected.port or 443)
                and not actual.username
                and not actual.password
                and not actual.fragment
                and not re.search(r"[\s\\]", url)
            )
        except ValueError:
            return False

    def _upload_remaining(self, context: CallContext, until: datetime) -> float:
        task_remaining = self.http.remaining(context)
        remaining = min(task_remaining, (until - self.http.clock.utc_now()).total_seconds())
        if remaining <= 0:
            raise self._error(context, "Gemini upload or processing timed out", retryable=True)
        return remaining

    async def _read_media(self, media: MediaRef, context: CallContext) -> bytes:
        if media.kind not in {"video", "audio", "image"} or not media.mime_type.startswith(
            media.kind + "/"
        ):
            raise self._error(context, "Unsupported media kind or MIME type", code="input_invalid")
        try:
            data = await asyncio.wait_for(
                asyncio.to_thread(media.path.read_bytes), timeout=self.http.remaining(context)
            )
        except OSError:
            raise self._error(context, "Cannot read local media", code="input_invalid") from None
        except TimeoutError:
            raise self._error(
                context, "Task deadline exceeded", code="job_deadline_exceeded"
            ) from None
        if not data or hashlib.sha256(data).hexdigest() != media.sha256:
            raise self._error(context, "Local media content hash mismatch", code="input_invalid")
        return data

    def _cache_key(
        self, media: MediaRef, profile: ModelProfile, credential: str
    ) -> tuple[str, ...]:
        return (
            profile.provider,
            self.connection.base_url,
            self.connection.api_key_env,
            hashlib.sha256(credential.encode()).hexdigest(),
            media.sha256,
            media.mime_type,
        )

    @staticmethod
    def _json(response: httpx.Response, context: CallContext) -> dict:
        try:
            value = response.json()
            if not isinstance(value, dict):
                raise TypeError
            return value
        except (TypeError, ValueError, UnicodeError):
            raise ProviderError(
                "Gemini returned malformed JSON", code="invalid_model_output", stage=context.role
            ) from None

    async def _processing_sleep(
        self, seconds: float, context: CallContext, until: datetime
    ) -> None:
        start = self.http.clock.utc_now()
        until = min(until, context.deadline_at)
        budget = self._upload_remaining(context, until)
        timeout = asyncio.timeout(budget)
        error = None
        try:
            # One allowance covers both recorder calls and sleep. Recheck the
            # injected clock after each await without restarting the wall timer.
            async with timeout:
                await context.recorder.record(
                    CallEvent(
                        logical_call_id=context.logical_call_id,
                        attempt_no=context.attempt_no,
                        event_type="started",
                        at=start,
                        phase="processing",
                    )
                )
                remaining = self._upload_remaining(context, until)
                await self.http.clock.sleep(min(seconds, remaining))
                self._upload_remaining(context, until)
                end = self.http.clock.utc_now()
                await context.recorder.record(
                    CallEvent(
                        logical_call_id=context.logical_call_id,
                        attempt_no=context.attempt_no,
                        event_type="succeeded",
                        at=end,
                        phase="processing",
                        elapsed_ms=max(0, int((end - start).total_seconds() * 1000)),
                    )
                )
                self._upload_remaining(context, until)
        except TimeoutError:
            expired = self.http.clock.utc_now() >= context.deadline_at or (
                timeout.expired() and until == context.deadline_at
            )
            error = self._error(
                context,
                "Task deadline exceeded" if expired else "Gemini file processing timed out",
                code="job_deadline_exceeded" if expired else "provider_unavailable",
                retryable=not expired,
            )
        if error is not None:
            raise error

    async def _upload(
        self,
        media: MediaRef,
        data: bytes,
        context: CallContext,
        headers: dict,
        until: datetime,
        acquired: list[tuple],
    ) -> _Upload:
        response = await self.http.request(
            "POST",
            self._url("upload/v1beta/files"),
            context,
            phase="upload",
            timeout_s=self._upload_remaining(context, until),
            headers={
                **headers,
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(len(data)),
                "X-Goog-Upload-Header-Content-Type": media.mime_type,
            },
            json={"file": {"displayName": f"auto-clip-{media.sha256[:16]}"}},
        )
        upload_url = response.headers.get("x-goog-upload-url")
        if not self._trusted_url(upload_url):
            raise self._error(context, "Gemini returned an untrusted upload URL")
        # The resumable URL is a capability; do not forward the API key to it.
        response = await self.http.request(
            "POST",
            upload_url,
            context,
            phase="upload",
            timeout_s=self._upload_remaining(context, until),
            headers={
                "Content-Type": media.mime_type,
                "Content-Length": str(len(data)),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            content=data,
        )
        info = self._json(response, context).get("file")
        if not isinstance(info, dict) or not re.fullmatch(
            r"files/[a-z0-9][a-z0-9-]{0,39}", str(info.get("name", ""))
        ):
            raise self._error(context, "Gemini returned an invalid file reference")
        handle = _Upload(name=info["name"], uri="", expires_at=self.http.clock.utc_now())
        acquired.append(
            (None, handle)
        )  # Record immediately so failed processing is also cleaned up.
        if not await self._ready_file(handle, info, media, context, headers, until):
            raise self._error(context, "Gemini uploaded file is already expired", retryable=True)
        return handle

    async def _ready_file(
        self,
        handle: _Upload,
        info: dict,
        media: MediaRef,
        context: CallContext,
        headers: dict,
        until: datetime,
    ) -> bool:
        handle.active = False
        while True:
            if info.get("name") != handle.name:
                raise self._error(context, "Gemini changed the file reference during processing")
            state = info.get("state")
            if state == "ACTIVE":
                break
            if state != "PROCESSING":
                raise self._error(context, "Gemini file processing failed")
            await self._processing_sleep(
                min(1.0, self._upload_remaining(context, until)), context, until
            )
            response = await self.http.request(
                "GET",
                self._url(f"v1beta/{handle.name}"),
                context,
                phase="processing",
                timeout_s=self._upload_remaining(context, until),
                headers=headers,
            )
            info = self._json(response, context)
        self._upload_remaining(context, until)
        if not self._trusted_url(info.get("uri")) or info.get("mimeType") != media.mime_type:
            raise self._error(context, "Gemini returned an invalid active file reference")
        expires = self.http.clock.utc_now() + timedelta(minutes=10)
        if "expirationTime" in info:
            try:
                reported = datetime.fromisoformat(info["expirationTime"])
                if reported.tzinfo is None:
                    raise ValueError
                expires = min(expires, reported)
            except (TypeError, ValueError, AttributeError):
                raise self._error(context, "Gemini returned invalid file expiration") from None
        if expires <= self.http.clock.utc_now():
            return False
        handle.uri, handle.expires_at, handle.active = info["uri"], expires, True
        return True

    async def _revalidate(
        self,
        handle: _Upload,
        media: MediaRef,
        context: CallContext,
        headers: dict,
        until: datetime,
    ) -> _Upload | None:
        # DELETE can take effect even when its response is lost. The saved ACTIVE
        # state is never evidence that a retained handle still exists.
        handle.active = False
        try:
            response = await self.http.request(
                "GET",
                self._url(f"v1beta/{handle.name}"),
                context,
                phase="processing",
                timeout_s=self._upload_remaining(context, until),
                headers=headers,
            )
        except ProviderError as error:
            if error.status_code in {404, 410}:
                return None
            raise
        if await self._ready_file(
            handle, self._json(response, context), media, context, headers, until
        ):
            return handle
        return None

    async def _cleanup(self, acquired: list[tuple], headers: dict, context: CallContext) -> None:
        # All deletes together have a five-second allowance, also bounded by the task deadline.
        until = self.http.clock.utc_now() + timedelta(seconds=5)
        for key, handle in reversed(acquired):
            try:
                remaining = min(
                    self.http.remaining(context),
                    (until - self.http.clock.utc_now()).total_seconds(),
                )
                if remaining <= 0:
                    continue
                await self.http.request(
                    "DELETE",
                    self._url(f"v1beta/{handle.name}"),
                    context,
                    phase="cleanup",
                    timeout_s=remaining,
                    headers=headers,
                )
            except ProviderError as error:
                if error.status_code in {404, 410}:
                    continue
                if (
                    key
                    and error.retryable
                    and handle.active
                    and handle.expires_at > self.http.clock.utc_now()
                ):
                    handle.active = False
                    self._uploads[key] = handle
                    while len(self._uploads) > 16:
                        self._uploads.pop(next(iter(self._uploads)))
                # Cleanup is best effort. The original generation error/cancellation survives.

    def _validator(self, schema: dict, context: CallContext):
        def external_ref(value):
            if isinstance(value, dict):
                return any(
                    (
                        key in {"$ref", "$dynamicRef"}
                        and isinstance(item, str)
                        and not item.startswith("#")
                    )
                    or external_ref(item)
                    for key, item in value.items()
                )
            return isinstance(value, list) and any(external_ref(item) for item in value)

        try:
            if external_ref(schema):
                raise ValueError
            validator = (
                validator_for(schema, default=None)
                if "$schema" in schema
                else validator_for(schema)
            )
            if validator is None:
                raise ValueError
            validator.check_schema(schema)
            root = Resource.from_contents(schema, default_specification=DRAFT202012)
            # Registry's default retrieval fails locally; it never opens a URL.
            registry = Registry().with_resource(root.id() or "", root).crawl()

            def check_refs(resource, resolver):
                if isinstance(resource.contents, dict):
                    if (
                        "$schema" in resource.contents
                        and validator_for(resource.contents, default=None) is None
                    ):
                        raise ValueError
                    for keyword in ("$ref", "$dynamicRef", "$recursiveRef"):
                        if keyword in resource.contents:
                            resolved = resolver.lookup(resource.contents[keyword])
                            validator.check_schema(resolved.contents)
                for child in resource.subresources():
                    check_refs(child, resolver.in_subresource(child))

            check_refs(root, registry.resolver_with_root(root))
            return validator(schema, registry=registry)
        except (
            schema_errors.SchemaError,
            CannotDetermineSpecification,
            Unresolvable,
            TypeError,
            ValueError,
            RecursionError,
        ):
            raise self._error(
                context,
                "Invalid or externally referenced output schema",
                code="configuration_invalid",
            ) from None

    def _result(
        self,
        response: httpx.Response,
        profile: ModelProfile,
        context: CallContext,
        validator,
        credential: str,
        defer_item_validation: str | None,
    ) -> CallResult[dict]:
        body = self._json(response, context)
        try:
            feedback = body.get("promptFeedback", {})
            if feedback.get("blockReason") not in {None, "BLOCK_REASON_UNSPECIFIED"}:
                raise ValueError
            candidates = body["candidates"]
            if len(candidates) != 1 or candidates[0].get("finishReason") != "STOP":
                raise ValueError
            candidate = candidates[0]
            if any(rating.get("blocked") for rating in candidate.get("safetyRatings", [])):
                raise ValueError
            parts = candidate["content"]["parts"]
            text = "".join(
                part["text"] for part in parts if not part.get("thought") and "text" in part
            )

            def reject_constant(value):
                raise ValueError

            def unique_keys(pairs):
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError
                    result[key] = value
                return result

            data = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_keys)
            if not isinstance(data, dict):
                raise TypeError
            validate_output(data, validator, defer_item_validation)
        except (schema_errors.SchemaError, Unresolvable, RecursionError):
            raise self._error(
                context, "Invalid output schema", code="configuration_invalid"
            ) from None
        except (
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            ValueError,
            schema_errors.ValidationError,
        ):
            raise self._error(
                context,
                "Gemini returned blocked, truncated or invalid structured output",
                code="invalid_model_output",
            ) from None

        def safe_id(value):
            return (
                value
                if isinstance(value, str)
                and credential not in value
                and re.fullmatch(r"[A-Za-z0-9._:-]{1,200}", value)
                else None
            )

        return CallResult(
            data=data,
            configured_model=profile.model,
            reported_model_version=safe_id(body.get("modelVersion")) or "unknown",
            request_id=safe_id(body.get("responseId"))
            or safe_id(response.headers.get("x-request-id")),
            usage=_usage(body),
        )

    async def generate(
        self, request: ModelRequest, profile: ModelProfile, context: CallContext
    ) -> CallResult[dict]:
        validate_role(self.connection, profile, context.role)
        if request.role != context.role or not isinstance(profile.options, GeminiOptions):
            raise self._error(
                context,
                "Request role or options do not match Gemini profile",
                code="configuration_invalid",
            )
        validator = self._validator(request.output_schema, context)
        credential = self.http.credential(context)
        headers = {"x-goog-api-key": credential}
        acquired: list[tuple[tuple[str, ...] | None, _Upload]] = []
        until = self.http.clock.utc_now() + timedelta(seconds=self.connection.upload_timeout_s)
        parts = []
        try:
            for media in request.media:
                data = await self._read_media(media, context)
                if media.kind == "image":
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": media.mime_type,
                                "data": base64.b64encode(data).decode("ascii"),
                            }
                        }
                    )
                    continue
                key = self._cache_key(media, profile, credential)
                handle = self._uploads.pop(key, None)
                if handle is not None and handle.expires_at > self.http.clock.utc_now():
                    acquired.append((None, handle))
                    handle = await self._revalidate(handle, media, context, headers, until)
                    if handle is None:
                        acquired.pop()
                    else:
                        acquired[-1] = (key, handle)
                else:
                    handle = None
                if handle is None:
                    handle = await self._upload(media, data, context, headers, until, acquired)
                    acquired[-1] = (key, handle)
                part = {"fileData": {"fileUri": handle.uri, "mimeType": media.mime_type}}
                if media.kind == "video":
                    part.update(
                        videoMetadata={"fps": profile.options.video_fps}, mediaProcessing="STATIC"
                    )
                parts.append(part)
            parts.append({"text": request.prompt})
            if request.payload:
                parts.append(
                    {"text": json.dumps(request.payload, ensure_ascii=False, allow_nan=False)}
                )
            response = await self.http.request(
                "POST",
                self._url(f"v1beta/models/{profile.model}:generateContent"),
                context,
                phase="generate",
                read_usage=_usage,
                headers=headers,
                json={
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": {
                        "thinkingConfig": {"thinkingLevel": profile.options.thinking_level.upper()},
                        "maxOutputTokens": profile.options.max_output_tokens,
                        "responseMimeType": "application/json",
                        "responseJsonSchema": request.output_schema,
                    },
                },
            )
            return self._result(
                response, profile, context, validator, credential, request.defer_item_validation
            )
        finally:
            await self._cleanup(acquired, headers, context)
