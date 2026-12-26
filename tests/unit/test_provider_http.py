import asyncio
import importlib
import logging
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from auto_clip.config import ProviderConnection
from auto_clip.providers.base import CallContext, ProviderError


class Recorder:
    def __init__(self):
        self.events = []

    async def record(self, event):
        self.events.append(event)


def context(recorder=None, seconds=10):
    return CallContext(
        job_id="j1",
        logical_call_id="c1",
        role="edit_planning",
        deadline_at=datetime.now(UTC) + timedelta(seconds=seconds),
        recorder=recorder or Recorder(),
    )


def connection(**kwargs):
    return ProviderConnection(type="gemini", api_key_env="TEST_KEY", **kwargs)


@pytest.mark.parametrize(
    "host,proxy,use_proxy,expected",
    [
        ("dashscope.aliyuncs.com", "127.0.0.1", False, "dashscope.aliyuncs.com"),
        ("dashscope.aliyuncs.com", "127.0.0.1", True, "127.0.0.1"),
        ("dashscope.aliyuncs.com", "proxy.example", False, "proxy.example"),
        ("dashscope.aliyuncs.com.example", "127.0.0.1", False, "127.0.0.1"),
    ],
)
def test_bailian_avoids_only_local_proxy_for_official_endpoint(
    monkeypatch, host, proxy, use_proxy, expected
):
    import anyio

    from auto_clip.providers.http import ProviderHTTP

    monkeypatch.setenv("HTTPS_PROXY", f"http://{proxy}:7897")
    monkeypatch.setenv("NO_PROXY", "localhost")
    monkeypatch.setenv("AUTO_CLIP_BAILIAN_USE_PROXY", "1" if use_proxy else "0")
    destinations = []

    async def offline(remote_host, **kwargs):
        destinations.append(remote_host)
        raise OSError("PRIVATE-PROXY-DETAILS")

    monkeypatch.setattr(anyio, "connect_tcp", offline)
    url = f"https://{host}/compatible-mode/v1"
    config = ProviderConnection(type="bailian", base_url=url, api_key_env="TEST_KEY")

    async def run():
        http = ProviderHTTP(config)
        recorder = Recorder()
        try:
            with pytest.raises(ProviderError) as caught:
                await http.request("POST", url + "/chat/completions", context(recorder))
            assert destinations == [expected]
            assert caught.value.retryable
            assert recorder.events[-1].provider_error_message == "ConnectError"
            assert "PRIVATE" not in repr(recorder.events)
        finally:
            await http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "status,retryable",
    [(429, True), (500, True), (503, True), (400, False), (401, False), (302, False)],
)
def test_single_attempt_classifies_errors_without_response_secrets(status, retryable):
    h = importlib.import_module("auto_clip.providers.http")

    async def run():
        calls = []
        recorder = Recorder()

        def handler(request):
            calls.append(request)
            return httpx.Response(
                status, text="PRIVATE-RESPONSE-KEY", headers={"Location": "https://evil.test"}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            http = h.ProviderHTTP(connection(), client=client, env={"TEST_KEY": "PRIVATE-AUTH-KEY"})
            with pytest.raises(ProviderError) as caught:
                await http.request(
                    "POST",
                    "https://generativelanguage.googleapis.com/v1beta/test",
                    context(recorder),
                    phase="generate",
                )
        assert caught.value.retryable is retryable
        assert len(calls) == 1
        assert "PRIVATE" not in str(caught.value) + repr(recorder.events)
        assert caught.value.__context__ is None
        assert recorder.events[-1].event_type == "failed"
        assert recorder.events[-1].provider_error_message == f"HTTP {status}"
        assert recorder.events[-1].elapsed_ms >= 0

    asyncio.run(run())


def test_429_exposes_sanitized_retry_after_to_job_budget_layer():
    h = importlib.import_module("auto_clip.providers.http")

    async def run():
        def handler(request):
            return httpx.Response(429, headers={"Retry-After": "7"}, text="PRIVATE")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            http = h.ProviderHTTP(connection(), client=client)
            with pytest.raises(ProviderError) as caught:
                await http.request(
                    "POST", "https://generativelanguage.googleapis.com/test", context()
                )
        assert caught.value.retry_after_s == 7
        assert "PRIVATE" not in str(caught.value)

    asyncio.run(run())


def test_transport_exception_is_sanitized_and_not_retained():
    h = importlib.import_module("auto_clip.providers.http")

    async def run():
        def handler(request):
            raise httpx.ReadTimeout("PRIVATE-AUTH-KEY", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            http = h.ProviderHTTP(connection(), client=client)
            call = context()
            with pytest.raises(ProviderError) as caught:
                await http.request("GET", "https://generativelanguage.googleapis.com/test", call)
            assert call.recorder.events[-1].provider_error_message == "ReadTimeout"
            assert caught.value.retryable
            assert "PRIVATE" not in str(caught.value)
            assert caught.value.__context__ is None

    asyncio.run(run())


def test_deadline_cancels_stalled_transport():
    h = importlib.import_module("auto_clip.providers.http")

    async def run():
        cancelled = []

        async def handler(request):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(True)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            http = h.ProviderHTTP(connection(), client=client)
            with pytest.raises(ProviderError) as caught:
                await http.request(
                    "GET", "https://generativelanguage.googleapis.com/test", context(seconds=0.1)
                )
            assert caught.value.code == "job_deadline_exceeded"
            assert cancelled == [True]

    asyncio.run(run())


def test_shared_connection_limit_and_current_credentials():
    h = importlib.import_module("auto_clip.providers.http")

    async def run():
        active = peak = 0

        async def handler(request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return httpx.Response(200, json={})

        env = {"TEST_KEY": "first-key"}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            http = h.ProviderHTTP(connection(max_concurrency=1), client=client, env=env)
            assert http.credential(context()) == "first-key"
            env["TEST_KEY"] = "rotated-key"
            assert http.credential(context()) == "rotated-key"
            await asyncio.gather(
                *(
                    http.request("GET", "https://generativelanguage.googleapis.com/test", context())
                    for _ in range(3)
                )
            )
            assert peak == 1

    asyncio.run(run())


def test_no_request_or_auth_forwarding_to_another_origin():
    h = importlib.import_module("auto_clip.providers.http")

    async def run():
        def handler(request):
            pytest.fail("Untrusted upload origin must never be contacted")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            http = h.ProviderHTTP(connection(), client=client)
            with pytest.raises(ProviderError):
                await http.request(
                    "POST",
                    "https://evil.test/upload",
                    context(),
                    headers={"x-goog-api-key": "private"},
                )

    asyncio.run(run())


@pytest.mark.parametrize("slow_event", ["started", "succeeded", "failed"])
@pytest.mark.parametrize("wall_clock_lags", [False, True])
def test_recorder_cannot_outlive_task_deadline(slow_event, wall_clock_lags):
    h = importlib.import_module("auto_clip.providers.http")

    class SlowRecorder(Recorder):
        async def record(self, event):
            if event.event_type == slow_event:
                await asyncio.sleep(0.15)
            await super().record(event)

    async def run():
        status = 500 if slow_event == "failed" else 200
        call_context = context(SlowRecorder(), seconds=0.04)

        class LaggingWallClock(h.SystemClock):
            def utc_now(self):
                return call_context.deadline_at - timedelta(milliseconds=40)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(status))
        ) as client:
            clock = LaggingWallClock() if wall_clock_lags else None
            http = h.ProviderHTTP(connection(), client=client, clock=clock)
            with pytest.raises(ProviderError) as caught:
                async with asyncio.timeout(0.1):
                    await http.request(
                        "GET",
                        "https://generativelanguage.googleapis.com/test",
                        call_context,
                    )
            assert caught.value.code == "job_deadline_exceeded"

    asyncio.run(run())


def test_provider_transport_logs_cannot_disclose_upload_session(caplog):
    h = importlib.import_module("auto_clip.providers.http")
    caplog.set_level(logging.DEBUG, logger="httpx")
    caplog.set_level(logging.DEBUG, logger="httpcore.http11")

    async def run():
        def handler(request):
            logging.getLogger("httpcore.http11").debug(
                "headers=%s", {"x-upload-url": str(request.url)}
            )
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            http = h.ProviderHTTP(connection(), client=client)
            await http.request(
                "POST",
                "https://generativelanguage.googleapis.com/upload?upload_id=PRIVATE-CAPABILITY",
                context(),
            )
        logging.getLogger("httpx").info("ordinary unrelated application log")

    asyncio.run(run())
    assert "PRIVATE-CAPABILITY" not in caplog.text
    assert "ordinary unrelated application log" in caplog.text


@pytest.mark.parametrize("slow_event", ["started", "succeeded", "failed"])
def test_recorder_respects_smaller_phase_timeout(slow_event):
    h = importlib.import_module("auto_clip.providers.http")

    class SlowRecorder(Recorder):
        async def record(self, event):
            if event.event_type == slow_event:
                await asyncio.sleep(0.15)
            await super().record(event)

    async def run():
        status = 500 if slow_event == "failed" else 200
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(status))
        ) as client:
            http = h.ProviderHTTP(connection(), client=client)
            with pytest.raises(ProviderError) as caught:
                async with asyncio.timeout(0.1):
                    await http.request(
                        "GET",
                        "https://generativelanguage.googleapis.com/test",
                        context(SlowRecorder(), seconds=5),
                        timeout_s=0.04,
                    )
            assert caught.value.retryable

    asyncio.run(run())
