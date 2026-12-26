"""Bailian Chat Completions with fresh-context media input and JSON Mode."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import timedelta

from jsonschema.exceptions import SchemaError, ValidationError
from referencing.exceptions import Unresolvable

from auto_clip.config import (
    BailianOptions,
    BailianVisionOptions,
    ModelProfile,
    ProviderConnection,
    validate_role,
)
from auto_clip.providers.bailian_media import media_data_uri
from auto_clip.providers.base import (
    CallContext,
    CallResult,
    ModelRequest,
    ProviderError,
    Usage,
    reported_count,
)
from auto_clip.providers.http import ProviderHTTP
from auto_clip.providers.structured import output_validator, parse_object, validate_output


def _video_sampling(options: BailianVisionOptions, payload: dict) -> dict:
    bounds = payload.get("video_presentation")
    end_ms = bounds.get("end_ms") if isinstance(bounds, dict) else None
    # Use the actual end (including any leading offset) when available.
    if type(end_ms) is not int or end_ms <= 0:
        end_ms = 300_000
    # Estimate from two sampled frames per visual group, one token per 32×32
    # pixels. Keep space for per-group timestamp tags and the JSON/text prompt.
    tokens_per_frame_pair = 225
    pairs = (options.target_input_tokens - 1500) // (tokens_per_frame_pair + 12)
    fps_for_target = (pairs * 200_000 // end_ms) / 100
    return {
        "fps": max(0.1, min(options.video_fps, fps_for_target)),
        "max_pixels": tokens_per_frame_pair * 32 * 32,
    }


def _usage(body: dict) -> Usage:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return Usage()
    prompt = usage.get("prompt_tokens_details")
    completion = usage.get("completion_tokens_details")
    return Usage(
        input_tokens=reported_count(usage.get("prompt_tokens")),
        output_tokens=reported_count(usage.get("completion_tokens")),
        cached_input_tokens=reported_count(prompt.get("cached_tokens"))
        if isinstance(prompt, dict) else None,
        reasoning_tokens=reported_count(completion.get("reasoning_tokens"))
        if isinstance(completion, dict) else None,
    )


class BailianBackend:
    def __init__(self, connection: ProviderConnection, *, http: ProviderHTTP | None = None):
        self.connection = connection
        self.http = http or ProviderHTTP(connection)
        self._semaphore = asyncio.Semaphore(connection.max_concurrency)

    async def aclose(self) -> None:
        await self.http.aclose()

    async def generate(
        self, request: ModelRequest, profile: ModelProfile, context: CallContext
    ) -> CallResult[dict]:
        validate_role(self.connection, profile, context.role)
        if request.role != context.role or not isinstance(profile.options, BailianOptions):
            raise ProviderError(
                "Invalid Bailian role or options", code="configuration_invalid", stage=context.role
            )
        invalid_schema = False
        try:
            validator = output_validator(request.output_schema)
        except (ValueError, TypeError, SchemaError, RecursionError):
            invalid_schema = True
        if invalid_schema:
            raise ProviderError(
                "Invalid or externally referenced output schema",
                code="configuration_invalid",
                stage=context.role,
            )
        options = profile.options
        vision_only = isinstance(options, BailianVisionOptions)
        # Inspect input before reading credentials; no media data or history enters logs.
        remaining = self.http.remaining(context)
        phase_deadline = min(
            context.deadline_at,
            self.http.clock.utc_now() + timedelta(seconds=self.connection.upload_timeout_s),
        )
        parts = []
        error = None
        try:
            async with asyncio.timeout(min(remaining, self.connection.upload_timeout_s)):
                async with self._semaphore:
                    for media in request.media:
                        if media.kind not in {"video", "image", "audio"}:
                            raise ProviderError(
                                "Unsupported Bailian input media",
                                code="input_invalid",
                                stage=context.role,
                            )
                        uri = await media_data_uri(media, options, phase_deadline)
                        if media.kind == "video":
                            video = {"type": "video_url", "video_url": {"url": uri}}
                            if vision_only:
                                video.update(_video_sampling(options, request.payload))
                            parts.append(video)
                        elif media.kind == "image":
                            parts.append({"type": "image_url", "image_url": {"url": uri}})
                        else:
                            parts.append(
                                {
                                    "type": "input_audio",
                                    "input_audio": {"data": uri, "format": "wav"},
                                }
                            )
        except TimeoutError:
            error = ProviderError(
                "Bailian media preparation exceeded deadline",
                code="job_deadline_exceeded"
                if self.http.clock.utc_now() >= context.deadline_at
                else "provider_unavailable",
                stage=context.role,
            )
        except ProviderError as caught:
            error = ProviderError(str(caught), code=caught.code, stage=context.role)
        if error:
            raise error
        text = request.prompt + "\nUse each property name at most once in each JSON object."
        text += "\nReturn only a JSON object matching this JSON Schema:\n"
        text += json.dumps(request.output_schema, ensure_ascii=False, allow_nan=False)
        if request.payload:
            text += "\nInput evidence:\n" + json.dumps(
                request.payload, ensure_ascii=False, allow_nan=False
            )
        parts.append({"type": "text", "text": text})
        credential = self.http.credential(context)
        model_fields = (
            {"enable_thinking": False} if vision_only
            else {"modalities": ["text"], "reasoning_effort": options.reasoning_effort}
        )
        response = await self.http.request(
            "POST",
            f"{self.connection.base_url}/chat/completions",
            context,
            read_usage=_usage,
            headers={
                "Authorization": f"Bearer {credential}",
                "X-DashScope-DataInspection": '{"input":"disable","output":"disable"}',
            },
            json={
                "model": profile.model,
                "messages": [{"role": "user", "content": parts}],
                **model_fields,
                "stream": False,
                "max_tokens": options.max_output_tokens,
                "response_format": {"type": "json_object"},
            },
        )
        result = None
        retryable_output = False

        def safe_id(value):
            return (
                value
                if isinstance(value, str) and credential not in value
                and re.fullmatch(r"[A-Za-z0-9._:-]{1,200}", value)
                else None
            )

        try:
            body = response.json()
            choices = body["choices"]
            if len(choices) != 1:
                raise ValueError
            choice = choices[0]
            finish_reason = choice["finish_reason"]
            message = choice.get("message") or {}
            request_id = safe_id(body.get("request_id")) or safe_id(body.get("id"))
            if finish_reason in {"content_filter", "content_filtered"} or message.get("refusal"):
                denied = ProviderError(
                    "Bailian explicitly filtered or refused the model result",
                    code="content_filtered", stage=context.role, request_id=request_id,
                    status_code=200,
                )
                await self.http._event(context, "failed", "generate", self.http.clock.utc_now(), denied)
                raise denied
            if finish_reason != "stop" or message.get("tool_calls"):
                raise ValueError
            retryable_output = True
            data = parse_object(message["content"], allow_identical_duplicates=True)
            validate_output(data, validator, request.defer_item_validation)

            result = CallResult[dict](
                data=data,
                configured_model=profile.model,
                reported_model_version=safe_id(body.get("model")) or "unknown",
                request_id=request_id,
                usage=_usage(body),
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            ValidationError,
            SchemaError,
            Unresolvable,
            RecursionError,
        ):
            pass
        if result is None:
            raise ProviderError(
                "Bailian returned blocked, truncated or invalid structured output",
                code="invalid_model_output",
                stage=context.role,
                retryable=retryable_output,
            )
        return result
