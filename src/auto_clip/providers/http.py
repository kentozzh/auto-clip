"""Single-attempt HTTP with injectable time, bounded concurrency and safe failures."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from urllib.request import getproxies

import httpx

from auto_clip.config import ProviderConnection
from auto_clip.providers.base import CallContext, CallEvent, Clock, ProviderError, Usage

_private_transport = ContextVar("auto_clip_private_transport", default=False)


class _TransportLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # HTTPX INFO logs entire URLs; HTTPcore DEBUG can log upload-session headers.
        # Our structured phase events replace those logs only within provider requests.
        return not _private_transport.get()


_transport_log_filter = _TransportLogFilter()


def _retry_after(header: str | None, now: datetime) -> float | None:
    if not header:
        return None
    try:
        seconds = float(header)
        if 0 <= seconds < float("inf"):
            return seconds
    except ValueError:
        pass
    try:
        date = parsedate_to_datetime(header)
        if date.tzinfo is not None:
            return max(0.0, (date - now).total_seconds())
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _bailian_screening_details(
    response: httpx.Response, credential: str
) -> tuple[str | None, str | None] | None:
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    details = body.get("error", body)
    if not isinstance(details, dict) or details.get("code") not in (
        "data_inspection_failed", "DataInspectionFailed",
    ):
        return None
    ids = (body.get("request_id"), details.get("request_id"), response.headers.get("x-request-id"))
    request_id = next((
        value for value in ids if isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9._:-]{1,200}", value)
        and (not credential or credential not in value)
    ), None)
    message = details.get("message")
    if not isinstance(message, str):
        return request_id, None
    if credential:
        message = message.replace(credential, "[redacted]")
    message = re.sub(r"[A-Za-z0-9+/=_-]{80,}", "[redacted]", message)
    return request_id, " ".join(message.split())[:1000] or None


def _protect_transport_logs() -> None:
    names = {"httpx", "httpcore"}
    names.update(name for name in logging.Logger.manager.loggerDict if name.startswith("httpcore."))
    for name in names:
        logger = logging.getLogger(name)
        if _transport_log_filter not in logger.filters:
            logger.addFilter(_transport_log_filter)


class SystemClock:
    def utc_now(self) -> datetime:
        return datetime.now(UTC)

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


def _origin(url: str) -> tuple[str, str | None, int]:
    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None or parsed.fragment:
        raise ValueError("untrusted URL")
    return parsed.scheme, parsed.hostname, parsed.port or 443


class ProviderHTTP:
    def __init__(
        self,
        connection: ProviderConnection,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        env: Mapping[str, str] | None = None,
    ):
        self.connection = connection
        self.clock = clock or SystemClock()
        self._env = os.environ if env is None else env
        self._client = client
        self._owns_client = client is None
        self._semaphore = asyncio.Semaphore(connection.max_concurrency)

    def _new_client(self) -> httpx.AsyncClient:
        # Only override a desktop proxy for the public mainland endpoint. Keep
        # HTTPX's normal certificate settings and never replay a POST on failure.
        mounts = {}
        if (
            self.connection.type == "bailian"
            and _origin(self.connection.base_url) == ("https", "dashscope.aliyuncs.com", 443)
            and self._env.get("AUTO_CLIP_BAILIAN_USE_PROXY") != "1"
        ):
            proxies = getproxies()
            proxy = proxies.get("https") or proxies.get("all") or ""
            host = urlsplit(proxy if "://" in proxy else "//" + proxy).hostname
            if host in {"localhost", "127.0.0.1", "::1"}:
                mounts["https://dashscope.aliyuncs.com"] = None
        return httpx.AsyncClient(follow_redirects=False, mounts=mounts)

    def credential(self, context: CallContext) -> str:
        value = self._env.get(self.connection.api_key_env)
        if not isinstance(value, str) or not value.strip():
            raise ProviderError(
                "Selected credential is missing or blank",
                code="configuration_invalid",
                stage=context.role,
            )
        return value

    def remaining(self, context: CallContext) -> float:
        remaining = (context.deadline_at - self.clock.utc_now()).total_seconds()
        if remaining <= 0:
            raise ProviderError(
                "Task deadline exceeded", code="job_deadline_exceeded", stage=context.role
            )
        return remaining

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _event(
        self,
        context: CallContext,
        event_type: str,
        phase: str,
        start: datetime,
        error: ProviderError | None = None,
        phase_deadline: datetime | None = None,
        usage: Usage | None = None,
    ) -> None:
        now = self.clock.utc_now()
        event = CallEvent(
            logical_call_id=context.logical_call_id,
            attempt_no=context.attempt_no,
            event_type=event_type,
            phase=phase,
            at=now,
            elapsed_ms=max(0, int((now - start).total_seconds() * 1000)),
            error_code=error.code if error else None,
            request_id=error.request_id if error else None,
            provider_error_message=error.provider_error_message if error else None,
            usage=usage if usage is not None else Usage(),
        )
        expired = False
        deadline = min(context.deadline_at, phase_deadline or context.deadline_at)
        timer = asyncio.timeout(max(0, (deadline - now).total_seconds()))
        try:
            async with timer:
                await context.recorder.record(event)
        except TimeoutError:
            expired = True
        if expired:
            job_expired = (
                timer.expired() and deadline == context.deadline_at
                or self.clock.utc_now() >= context.deadline_at
            )
            raise ProviderError(
                "Call event recording deadline exceeded",
                code="job_deadline_exceeded" if job_expired else "provider_unavailable",
                stage=context.role,
                retryable=not job_expired,
            )
        self._phase_remaining(context, phase_deadline)

    def _phase_remaining(self, context: CallContext, deadline: datetime | None) -> float:
        task_remaining = self.remaining(context)
        remaining = (
            (deadline - self.clock.utc_now()).total_seconds() if deadline else task_remaining
        )
        if remaining <= 0:
            raise ProviderError(
                "Provider phase deadline exceeded", stage=context.role, retryable=True
            )
        return min(remaining, task_remaining)

    async def request(
        self,
        method: str,
        url: str,
        context: CallContext,
        *,
        phase: str = "generate",
        timeout_s: float | None = None,
        read_usage: Callable[[dict], Usage] | None = None,
        **kwargs,
    ) -> httpx.Response:
        # Returned upload URLs may contain session tokens; never forward auth to other origins.
        safe_origin = False
        try:
            safe_origin = _origin(url) == _origin(self.connection.base_url)
        except (ValueError, TypeError):
            pass
        if not safe_origin:
            raise ProviderError(
                "Provider returned an untrusted request origin",
                code="invalid_model_output",
                stage=context.role,
            )
        remaining = self.remaining(context)
        allowed = self.connection.request_timeout_s
        if timeout_s is not None:
            allowed = min(allowed, timeout_s)
        if allowed <= 0:
            raise ProviderError(
                "Request phase deadline exceeded", stage=context.role, retryable=True
            )
        budget = min(remaining, allowed)
        start = self.clock.utc_now()
        phase_deadline = min(context.deadline_at, start + timedelta(seconds=budget))
        await self._event(context, "started", phase, start, phase_deadline=phase_deadline)
        budget = self._phase_remaining(context, phase_deadline)
        error = None
        response = None
        try:
            async with asyncio.timeout(budget):
                async with self._semaphore:
                    # No SDK retries and no implicit redirects, including injected clients.
                    if self._client is None:
                        self._client = self._new_client()
                    _protect_transport_logs()
                    kwargs["follow_redirects"] = False
                    kwargs["timeout"] = self._phase_remaining(context, phase_deadline)
                    token = _private_transport.set(True)
                    try:
                        response = await self._client.request(method, url, **kwargs)
                    finally:
                        _private_transport.reset(token)
                    self._phase_remaining(context, phase_deadline)
        except ProviderError as caught:
            error = caught
        except (TimeoutError, httpx.TimeoutException) as caught:
            expired = (context.deadline_at - self.clock.utc_now()).total_seconds() <= 0
            error = ProviderError(
                "Task deadline exceeded" if expired else "Provider request timed out",
                code="job_deadline_exceeded" if expired else "provider_unavailable",
                stage=context.role,
                retryable=not expired,
                provider_error_message=type(caught).__name__,
            )
        except httpx.RequestError as caught:
            error = ProviderError(
                "Provider transport failed", stage=context.role, retryable=True,
                provider_error_message=type(caught).__name__,
            )
        if error is None and response is not None and not 200 <= response.status_code < 300:
            status = response.status_code
            screening = None
            if self.connection.type == "bailian" and status == 400:
                auth = response.request.headers.get("Authorization", "")
                screening = _bailian_screening_details(response, auth.partition(" ")[2])
            content_filtered = screening is not None
            request_id, provider_message = screening or (None, f"HTTP {status}")
            error = ProviderError(
                "Bailian content safety screening blocked the request"
                if content_filtered else f"Provider HTTP {status}",
                code="content_filtered" if content_filtered else "provider_unavailable",
                stage=context.role,
                retryable=status == 429 or status >= 500,
                status_code=status,
                request_id=request_id,
                provider_error_message=provider_message,
                retry_after_s=(
                    _retry_after(response.headers.get("Retry-After"), self.clock.utc_now())
                    if status == 429
                    else None
                ),
            )
        usage = None
        if response is not None and read_usage is not None:
            try:
                body = response.json()
                if isinstance(body, dict):
                    usage = read_usage(body)
            except (ValueError, TypeError, ArithmeticError, RecursionError):
                pass
        if error is not None:
            await self._event(
                context, "failed", phase, start, error, phase_deadline=phase_deadline, usage=usage
            )
            # Raise outside the except block: don't retain requests/headers in exception context.
            raise error
        await self._event(
            context, "succeeded", phase, start, phase_deadline=phase_deadline, usage=usage
        )
        return response
