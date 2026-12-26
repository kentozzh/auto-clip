"""Native Gemini HTTP boundary tests; never call a paid service."""

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from auto_clip.config import ModelProfile, ProviderConnection
from auto_clip.models import MediaRef
from auto_clip.providers.base import CallContext, ModelRequest, ProviderError


class FakeClock:
    def __init__(self):
        self.now = datetime(2026, 11, 16, tzinfo=UTC)

    def utc_now(self):
        return self.now

    async def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)


class Recorder:
    def __init__(self):
        self.events = []

    async def record(self, event):
        self.events.append(event)


SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string", "minLength": 1}},
    "required": ["summary"],
    "additionalProperties": False,
}


def response_body(text='{"summary":"A confrontation."}', finish="STOP"):
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": finish,
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 43,
            "candidatesTokenCount": 9,
            "totalTokenCount": 55,
            "thoughtsTokenCount": 3,
        },
        "modelVersion": "gemini-3.8-flash-001",
        "responseId": "native-response-1",
    }


def media_file(tmp_path, *, kind="video", mime="video/mp4", data=b"native audio-video bytes"):
    path = tmp_path / ("sample.mp4" if kind == "video" else "frame.png")
    path.write_bytes(data)
    return MediaRef(path=path, sha256=hashlib.sha256(data).hexdigest(), mime_type=mime, kind=kind)


def file_body(clock, *, state="ACTIVE", name="files/asset-1", expires=600):
    return {
        "name": name,
        "uri": f"https://generativelanguage.googleapis.com/v1beta/{name}",
        "mimeType": "video/mp4",
        "state": state,
        "expirationTime": (clock.utc_now() + timedelta(seconds=expires)).isoformat(),
    }


def context(clock, recorder, *, role="episode_understanding", seconds=600):
    return CallContext(
        job_id="job-1",
        logical_call_id="understand-1",
        deadline_at=clock.utc_now() + timedelta(seconds=seconds),
        role=role,
        recorder=recorder,
    )


def profile(model="gemini-3.8-flash", *, provider="vision"):
    return ModelProfile(
        provider=provider,
        model=model,
        options={"thinking_level": "low", "video_fps": 2.0, "max_output_tokens": 2000},
    )


def backend(handler, clock, *, connection=None, env=None):
    from auto_clip.providers.gemini import GeminiBackend
    from auto_clip.providers.http import ProviderHTTP

    connection = connection or ProviderConnection(type="gemini", api_key_env="TEST_GEM_KEY")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    http = ProviderHTTP(
        connection,
        client=client,
        clock=clock,
        env={"TEST_GEM_KEY": "secret-never-in-errors"} if env is None else env,
    )
    return GeminiBackend(connection, http=http), client


def test_video_upload_waits_for_active_and_counts_elapsed(tmp_path):
    async def run():
        clock, recorder, requests = FakeClock(), Recorder(), []
        media = media_file(tmp_path)

        def handler(req):
            requests.append(req)
            clock.now += timedelta(milliseconds=200)
            if req.url.path == "/upload/v1beta/files":
                return httpx.Response(
                    200,
                    headers={
                        "X-Goog-Upload-URL": "https://generativelanguage.googleapis.com/upload/session-1"
                    },
                )
            if req.url.path == "/upload/session-1":
                assert req.content == b"native audio-video bytes"
                return httpx.Response(200, json={"file": file_body(clock, state="PROCESSING")})
            if req.method == "GET":
                return httpx.Response(200, json=file_body(clock))
            if req.method == "DELETE":
                return httpx.Response(200, json={})
            return httpx.Response(200, json=response_body())

        gateway, client = backend(handler, clock)
        async with client:
            result = await gateway.generate(
                ModelRequest(
                    role="episode_understanding",
                    prompt="Explain the video",
                    media=(media,),
                    output_schema=SCHEMA,
                ),
                profile(),
                context(clock, recorder),
            )
        assert result.data == {"summary": "A confrontation."}
        assert result.configured_model == "gemini-3.8-flash"
        assert result.reported_model_version == "gemini-3.8-flash-001"
        assert result.request_id == "native-response-1"
        assert result.usage.input_tokens == 43
        assert result.usage.output_tokens == 9
        assert [req.method for req in requests] == ["POST", "POST", "GET", "POST", "DELETE"]
        body = json.loads(requests[-2].content)
        assert body["contents"] == [
            {
                "role": "user",
                "parts": [
                    {
                        "fileData": {
                            "fileUri": "https://generativelanguage.googleapis.com/v1beta/files/asset-1",
                            "mimeType": "video/mp4",
                        },
                        "videoMetadata": {"fps": 2.0},
                        "mediaProcessing": "STATIC",
                    },
                    {"text": "Explain the video"},
                ],
            }
        ]
        assert body["generationConfig"] == {
            "thinkingConfig": {"thinkingLevel": "LOW"},
            "maxOutputTokens": 2000,
            "responseMimeType": "application/json",
            "responseJsonSchema": SCHEMA,
        }
        phases = {event.phase for event in recorder.events}
        assert {"upload", "processing", "generate", "cleanup"} <= phases
        assert sum(e.elapsed_ms or 0 for e in recorder.events if e.phase == "processing") >= 1000
        assert media.sha256 == hashlib.sha256(b"native audio-video bytes").hexdigest()

    asyncio.run(run())


@pytest.mark.parametrize("state", ["FAILED", "STATE_UNSPECIFIED"])
def test_failed_processing_never_generates_and_cleans_up(tmp_path, state):
    async def run():
        clock, requests = FakeClock(), []

        def handler(req):
            requests.append(req)
            if req.url.path == "/upload/v1beta/files":
                return httpx.Response(
                    200,
                    headers={
                        "x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/session"
                    },
                )
            if req.method == "DELETE":
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"file": file_body(clock, state=state)})

        gateway, client = backend(handler, clock)
        async with client:
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    ModelRequest(
                        role="episode_understanding",
                        prompt="Explain",
                        media=(media_file(tmp_path),),
                        output_schema=SCHEMA,
                    ),
                    profile(),
                    context(clock, Recorder()),
                )
            assert error.value.code == "provider_unavailable"
        assert not any(":generateContent" in str(req.url) for req in requests)
        assert requests[-1].method == "DELETE"

    asyncio.run(run())


@pytest.mark.parametrize(
    "body",
    [
        response_body("{broken"),
        response_body('{"summary": 7}'),
        response_body('{"summary":"complete"}', "MAX_TOKENS"),
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"candidates": [{"finishReason": "SAFETY"}]},
        response_body("[]"),
    ],
)
def test_invalid_model_output_is_explicit_without_hidden_retry(body):
    async def run():
        clock, requests = FakeClock(), []

        def handler(req):
            requests.append(req)
            return httpx.Response(200, json=body)

        gateway, client = backend(handler, clock)
        async with client:
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    ModelRequest(role="edit_planning", prompt="Plan", output_schema=SCHEMA),
                    profile(),
                    context(clock, Recorder(), role="edit_planning"),
                )
            assert error.value.code == "invalid_model_output"
        assert not error.value.retryable
        assert len(requests) == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "status,retryable",
    [(429, True), (500, True), (503, True), (400, False), (401, False), (404, False)],
)
def test_provider_errors_are_bounded_and_classified(status, retryable):
    async def run():
        clock, requests = FakeClock(), []

        def handler(req):
            requests.append(req)
            return httpx.Response(status, json={"error": {"message": "secret-never-in-errors"}})

        gateway, client = backend(handler, clock)
        async with client:
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    ModelRequest(role="edit_planning", prompt="Plan"),
                    profile(),
                    context(clock, Recorder(), role="edit_planning"),
                )
            assert error.value.retryable is retryable
        assert "secret-never-in-errors" not in str(error.value)
        assert len(requests) == 1

    asyncio.run(run())


def test_upload_and_processing_share_one_timeout(tmp_path):
    async def run():
        clock, recorder, requests = FakeClock(), Recorder(), []

        def handler(req):
            requests.append(req)
            if req.url.path == "/upload/v1beta/files":
                clock.now += timedelta(seconds=1)
                return httpx.Response(
                    200,
                    headers={
                        "x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/session"
                    },
                )
            if req.method == "DELETE":
                return httpx.Response(200, json={})
            if req.method == "GET":
                return httpx.Response(200, json=file_body(clock, state="PROCESSING"))
            clock.now += timedelta(seconds=1)
            return httpx.Response(200, json={"file": file_body(clock, state="PROCESSING")})

        connection = ProviderConnection(
            type="gemini", api_key_env="TEST_GEM_KEY", upload_timeout_s=3
        )
        gateway, client = backend(handler, clock, connection=connection)
        start = clock.utc_now()
        async with client:
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    ModelRequest(
                        role="episode_understanding",
                        prompt="Explain",
                        media=(media_file(tmp_path),),
                    ),
                    profile(),
                    context(clock, recorder),
                )
            assert (clock.utc_now() - start).total_seconds() <= 3
        assert error.value.code == "provider_unavailable"
        assert error.value.retryable
        assert not any(":generateContent" in str(req.url) for req in requests)
        assert requests[-1].method == "DELETE"

    asyncio.run(run())


@pytest.mark.parametrize(
    "upload_url",
    [
        "https://attacker.test/upload",
        "http://generativelanguage.googleapis.com/upload",
        "https://generativelanguage.googleapis.com:444/upload",
    ],
)
def test_untrusted_upload_urls_never_receive_media_or_credentials(tmp_path, upload_url):
    async def run():
        clock, requests = FakeClock(), []

        def handler(req):
            requests.append(req)
            return httpx.Response(200, headers={"x-goog-upload-url": upload_url})

        gateway, client = backend(handler, clock)
        async with client:
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    ModelRequest(
                        role="episode_understanding",
                        prompt="Explain",
                        media=(media_file(tmp_path),),
                    ),
                    profile(),
                    context(clock, Recorder()),
                )
            assert error.value.code == "provider_unavailable"
        assert len(requests) == 1

    asyncio.run(run())


def test_local_hash_mismatch_is_rejected_before_upload(tmp_path):
    async def run():
        clock, requests = FakeClock(), []
        media = media_file(tmp_path)
        media.path.write_bytes(b"changed content")

        def handler(req):
            requests.append(req)
            return httpx.Response(200, json=response_body())

        gateway, client = backend(handler, clock)
        async with client:
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    ModelRequest(role="episode_understanding", prompt="Explain", media=(media,)),
                    profile(),
                    context(clock, Recorder()),
                )
            assert error.value.code == "input_invalid"
        assert requests == []

    asyncio.run(run())


def test_independent_image_planning_uses_selected_model_and_payload(tmp_path):
    async def run():
        clock, requests = FakeClock(), []

        def handler(req):
            requests.append(req)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "do not parse this"},
                                    {"text": '{"summary":"ok"}'},
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ]
                },
            )

        gateway, client = backend(handler, clock)
        media = media_file(tmp_path, kind="image", mime="image/png", data=b"image bytes")
        async with client:
            for prompt in ("first prompt", "second prompt"):
                result = await gateway.generate(
                    ModelRequest(
                        role="edit_planning",
                        prompt=prompt,
                        media=(media,),
                        payload={"events": ["current only"]},
                        output_schema=SCHEMA,
                    ),
                    profile("gemini-3.5-flash-lite"),
                    context(clock, Recorder(), role="edit_planning"),
                )
        body = json.loads(requests[-1].content)
        assert requests[-1].url.path.endswith("/models/gemini-3.5-flash-lite:generateContent")
        assert len(body["contents"]) == 1
        assert body["contents"][0]["parts"][0] == {
            "inlineData": {"mimeType": "image/png", "data": "aW1hZ2UgYnl0ZXM="}
        }
        assert "first prompt" not in requests[-1].content.decode()
        assert "second prompt" in requests[-1].content.decode()
        assert json.loads(body["contents"][0]["parts"][-1]["text"]) == {"events": ["current only"]}
        assert result.reported_model_version == "unknown"
        assert result.usage.input_tokens is None

    asyncio.run(run())


def test_failed_cleanup_handle_reused_then_refreshed_after_expiry_and_key_rotation(tmp_path):
    async def run():
        clock, requests, env = FakeClock(), [], {"TEST_GEM_KEY": "key-first"}
        uploads = 0

        def handler(req):
            nonlocal uploads
            requests.append(req)
            if req.url.path == "/upload/v1beta/files":
                uploads += 1
                return httpx.Response(
                    200,
                    headers={
                        "x-goog-upload-url": f"https://generativelanguage.googleapis.com/upload/session-{uploads}"
                    },
                )
            if req.url.path.startswith("/upload/session-"):
                assert "x-goog-api-key" not in req.headers
                return httpx.Response(
                    200, json={"file": file_body(clock, name=f"files/asset-{uploads}", expires=5)}
                )
            if req.method == "DELETE":
                return httpx.Response(503)
            if req.method == "GET":
                return httpx.Response(
                    200, json=file_body(clock, name=f"files/asset-{uploads}", expires=5)
                )
            return httpx.Response(200, json=response_body())

        gateway, client = backend(handler, clock, env=env)
        media = media_file(tmp_path)
        request = ModelRequest(
            role="episode_understanding", prompt="Explain", media=(media,), output_schema=SCHEMA
        )
        async with client:
            await gateway.generate(request, profile(), context(clock, Recorder()))
            await gateway.generate(request, profile(), context(clock, Recorder()))
            assert uploads == 1
            assert len([req for req in requests if req.method == "GET"]) == 1
            clock.now += timedelta(seconds=6)
            await gateway.generate(request, profile(), context(clock, Recorder()))
            assert uploads == 2
            env["TEST_GEM_KEY"] = "key-rotated"
            await gateway.generate(request, profile(), context(clock, Recorder()))
            assert uploads == 3
            await gateway.generate(
                request, profile(provider="different-connection"), context(clock, Recorder())
            )
            assert uploads == 4
        assert media.sha256 == hashlib.sha256(b"native audio-video bytes").hexdigest()
        generations = [req for req in requests if ":generateContent" in str(req.url)]
        assert generations[-1].headers["x-goog-api-key"] == "key-rotated"

    asyncio.run(run())


def test_cancellation_preserved_and_uploaded_file_deleted(tmp_path):
    async def run():
        clock, requests = FakeClock(), []

        def handler(req):
            requests.append(req)
            if req.url.path == "/upload/v1beta/files":
                return httpx.Response(
                    200,
                    headers={
                        "x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/session"
                    },
                )
            if req.url.path == "/upload/session":
                return httpx.Response(200, json={"file": file_body(clock)})
            if req.method == "DELETE":
                return httpx.Response(503)
            raise asyncio.CancelledError

        gateway, client = backend(handler, clock)
        with pytest.raises(asyncio.CancelledError):
            async with client:
                await gateway.generate(
                    ModelRequest(
                        role="episode_understanding",
                        prompt="Explain",
                        media=(media_file(tmp_path),),
                    ),
                    profile(),
                    context(clock, Recorder()),
                )
        assert requests[-1].method == "DELETE"

    asyncio.run(run())


def test_invalid_schema_rejected_before_paid_request():
    async def run():
        clock, requests = FakeClock(), []

        def handler(req):
            requests.append(req)
            return httpx.Response(200, json=response_body())

        gateway, client = backend(handler, clock)
        async with client:
            for schema in ({"type": "wrong"}, {"$ref": "https://untrusted.test/schema"}):
                with pytest.raises(ProviderError) as error:
                    await gateway.generate(
                        ModelRequest(role="edit_planning", prompt="Plan", output_schema=schema),
                        profile(),
                        context(clock, Recorder(), role="edit_planning"),
                    )
                assert error.value.code == "configuration_invalid"
        assert requests == []

    asyncio.run(run())


def test_bad_json_duplicate_keys_are_not_silently_accepted():
    async def run():
        clock = FakeClock()
        gateway, client = backend(
            lambda req: httpx.Response(
                200, json=response_body('{"summary":"first", "summary":"second"}')
            ),
            clock,
        )
        with pytest.raises(ProviderError) as error:
            async with client:
                await gateway.generate(
                    ModelRequest(role="edit_planning", prompt="Plan", output_schema=SCHEMA),
                    profile(),
                    context(clock, Recorder(), role="edit_planning"),
                )
        assert error.value.code == "invalid_model_output"

    asyncio.run(run())


def test_processing_wait_timeout_is_classified_and_cleanup_keeps_original_error(tmp_path):
    class TimingOutClock(FakeClock):
        async def sleep(self, seconds):
            raise TimeoutError("unsafe provider text")

    async def run():
        clock, requests = TimingOutClock(), []

        def handler(req):
            requests.append(req)
            if req.url.path == "/upload/v1beta/files":
                return httpx.Response(
                    200,
                    headers={
                        "x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/session"
                    },
                )
            if req.method == "DELETE":
                return httpx.Response(503)
            return httpx.Response(200, json={"file": file_body(clock, state="PROCESSING")})

        gateway, client = backend(handler, clock)
        with pytest.raises(ProviderError) as error:
            async with client:
                await gateway.generate(
                    ModelRequest(
                        role="episode_understanding",
                        prompt="Explain",
                        media=(media_file(tmp_path),),
                    ),
                    profile(),
                    context(clock, Recorder()),
                )
        assert error.value.retryable
        assert "unsafe provider text" not in str(error.value)
        assert requests[-1].method == "DELETE"

    asyncio.run(run())


def test_provider_echoed_credentials_never_enter_result_metadata():
    async def run():
        clock = FakeClock()
        body = response_body()
        body.update(responseId="secret-never-in-errors", modelVersion="secret-never-in-errors")
        gateway, client = backend(lambda req: httpx.Response(200, json=body), clock)
        async with client:
            result = await gateway.generate(
                ModelRequest(role="edit_planning", prompt="Plan", output_schema=SCHEMA),
                profile(),
                context(clock, Recorder(), role="edit_planning"),
            )
        assert result.request_id is None
        assert result.reported_model_version == "unknown"

    asyncio.run(run())


class FileLifecycleService:
    def __init__(self, clock, *, delete_status=503, revalidation="ACTIVE"):
        self.clock = clock
        self.delete_status = delete_status
        self.revalidation = revalidation
        self.requests = []
        self.uploads = 0

    def __call__(self, req):
        self.requests.append(req)
        if req.url.path == "/upload/v1beta/files":
            self.uploads += 1
            return httpx.Response(
                200,
                headers={
                    "x-goog-upload-url": f"https://generativelanguage.googleapis.com/upload/session-{self.uploads}"
                },
            )
        if req.url.path.startswith("/upload/session-"):
            return httpx.Response(
                200, json={"file": file_body(self.clock, name=f"files/asset-{self.uploads}")}
            )
        if req.method == "GET":
            if isinstance(self.revalidation, int):
                return httpx.Response(self.revalidation)
            if self.revalidation == "timeout":
                raise httpx.ReadTimeout("private upload detail")
            return httpx.Response(
                200,
                json=file_body(
                    self.clock,
                    name="files/asset-1",
                    expires=-1 if self.revalidation == "expired" else 600,
                    state="ACTIVE" if self.revalidation == "expired" else self.revalidation,
                ),
            )
        if req.method == "DELETE":
            return httpx.Response(self.delete_status)
        return httpx.Response(200, json=response_body())


@pytest.mark.parametrize("delete_status", [404, 410])
def test_missing_on_cleanup_is_not_cached_for_next_generation(tmp_path, delete_status):
    async def run():
        clock = FakeClock()
        service = FileLifecycleService(clock, delete_status=delete_status)
        gateway, client = backend(service, clock)
        media = media_file(tmp_path)
        request = ModelRequest(
            role="episode_understanding", prompt="Explain", media=(media,), output_schema=SCHEMA
        )
        async with client:
            await gateway.generate(request, profile(), context(clock, Recorder()))
            await gateway.generate(request, profile(), context(clock, Recorder()))
        assert service.uploads == 2
        assert not any(req.method == "GET" for req in service.requests)
        assert media.sha256 == hashlib.sha256(b"native audio-video bytes").hexdigest()

    asyncio.run(run())


@pytest.mark.parametrize("revalidation", [404, 410, "expired"])
def test_retained_file_missing_or_expired_is_reuploaded_before_generation(tmp_path, revalidation):
    async def run():
        clock = FakeClock()
        service = FileLifecycleService(clock, revalidation=revalidation)
        gateway, client = backend(service, clock)
        media = media_file(tmp_path)
        request = ModelRequest(
            role="episode_understanding", prompt="Explain", media=(media,), output_schema=SCHEMA
        )
        async with client:
            await gateway.generate(request, profile(), context(clock, Recorder()))
            await gateway.generate(request, profile(), context(clock, Recorder()))
        assert service.uploads == 2
        generations = [req for req in service.requests if ":generateContent" in req.url.path]
        assert len(generations) == 2
        assert json.loads(generations[-1].content)["contents"][0]["parts"][0]["fileData"][
            "fileUri"
        ].endswith("/files/asset-2")
        assert media.sha256 == hashlib.sha256(b"native audio-video bytes").hexdigest()

    asyncio.run(run())


@pytest.mark.parametrize("revalidation", [503, "timeout", "FAILED"])
def test_uncertain_or_failed_revalidation_never_generates_from_cached_uri(tmp_path, revalidation):
    async def run():
        clock = FakeClock()
        service = FileLifecycleService(clock, revalidation=revalidation)
        gateway, client = backend(service, clock)
        request = ModelRequest(
            role="episode_understanding", prompt="Explain", media=(media_file(tmp_path),)
        )
        async with client:
            await gateway.generate(request, profile(), context(clock, Recorder()))
            with pytest.raises(ProviderError) as error:
                await gateway.generate(request, profile(), context(clock, Recorder()))
        assert error.value.code == "provider_unavailable"
        assert len([req for req in service.requests if ":generateContent" in req.url.path]) == 1
        assert service.uploads == 1
        assert "private upload detail" not in str(error.value)

    asyncio.run(run())


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"summary": {"$ref": "#/$defs/missing"}}},
        {"type": "object", "properties": {"summary": {"$ref": "#missing-anchor"}}},
        {"$schema": "https://untrusted.test/unknown-dialect", "type": "object"},
    ],
)
def test_unresolved_internal_schema_rejected_before_paid_request(schema):
    async def run():
        clock, requests = FakeClock(), []

        def handler(req):
            requests.append(req)
            return httpx.Response(200, json=response_body())

        gateway, client = backend(handler, clock)
        async with client:
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    ModelRequest(role="edit_planning", prompt="Plan", output_schema=schema),
                    profile(),
                    context(clock, Recorder(), role="edit_planning"),
                )
        assert error.value.code == "configuration_invalid"
        assert requests == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "object",
            "$defs": {"summary": {"type": "string"}},
            "properties": {"summary": {"$ref": "#/$defs/summary"}},
            "required": ["summary"],
        },
        {
            "type": "object",
            "$defs": {"text": {"$anchor": "text", "type": "string"}},
            "properties": {"summary": {"$ref": "#text"}},
            "required": ["summary"],
        },
    ],
)
def test_internal_schema_references_remain_validated(schema):
    async def run():
        clock, requests = FakeClock(), []

        def handler(req):
            requests.append(req)
            return httpx.Response(
                200,
                json=response_body('{"summary":7}' if len(requests) == 2 else '{"summary":"ok"}'),
            )

        gateway, client = backend(handler, clock)
        request = ModelRequest(role="edit_planning", prompt="Plan", output_schema=schema)
        async with client:
            result = await gateway.generate(
                request, profile(), context(clock, Recorder(), role="edit_planning")
            )
            assert result.data == {"summary": "ok"}
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    request, profile(), context(clock, Recorder(), role="edit_planning")
                )
        assert error.value.code == "invalid_model_output"
        assert len(requests) == 2

    asyncio.run(run())


@pytest.mark.parametrize("event_type", ["started", "succeeded"])
@pytest.mark.parametrize("budget", ["task", "upload"])
def test_processing_recorders_cannot_outlive_task_or_upload_budget(tmp_path, event_type, budget):
    class StationaryClock(FakeClock):
        async def sleep(self, seconds):
            pass

    class StalledProcessingRecorder(Recorder):
        async def record(self, event):
            await super().record(event)
            if event.phase == "processing" and event.event_type == event_type:
                await asyncio.Event().wait()

    async def run():
        clock, recorder, requests = StationaryClock(), StalledProcessingRecorder(), []

        def handler(req):
            requests.append(req)
            if req.url.path == "/upload/v1beta/files":
                return httpx.Response(
                    200,
                    headers={
                        "x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/session"
                    },
                )
            if req.url.path == "/upload/session":
                if budget == "upload":
                    clock.now += timedelta(seconds=0.975)
                return httpx.Response(200, json={"file": file_body(clock, state="PROCESSING")})
            if req.method == "DELETE":
                return httpx.Response(200, json={})
            return httpx.Response(200, json=file_body(clock))

        connection = ProviderConnection(
            type="gemini", api_key_env="TEST_GEM_KEY", upload_timeout_s=1
        )
        gateway, client = backend(handler, clock, connection=connection)
        call_context = context(clock, recorder, seconds=0.025 if budget == "task" else 10)
        async with client:
            with pytest.raises(ProviderError) as error:
                await asyncio.wait_for(
                    gateway.generate(
                        ModelRequest(
                            role="episode_understanding",
                            prompt="Explain",
                            media=(media_file(tmp_path),),
                        ),
                        profile(),
                        call_context,
                    ),
                    timeout=0.2,
                )
        assert error.value.code == (
            "job_deadline_exceeded" if budget == "task" else "provider_unavailable"
        )
        assert error.value.retryable is (budget == "upload")
        assert any(
            event.phase == "processing" and event.event_type == event_type
            for event in recorder.events
        )
        assert not any(":generateContent" in req.url.path for req in requests)
        assert requests[-1].method == "DELETE"

    asyncio.run(run())
