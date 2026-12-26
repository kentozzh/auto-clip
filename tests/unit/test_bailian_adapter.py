import asyncio
import base64
import hashlib
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from auto_clip.config import ModelProfile, ProviderConnection
from auto_clip.models import MediaRef
from auto_clip.providers.base import CallContext, ModelRequest, ProviderError
from auto_clip.providers.http import ProviderHTTP


class Recorder:
    def __init__(self):
        self.events = []

    async def record(self, event):
        self.events.append(event)


def context(role="episode_understanding"):
    return CallContext("job", "qwen-1", datetime.now(UTC) + timedelta(seconds=60), role, Recorder())


def profile():
    return ModelProfile(provider="cloud", model="qwen3.8-omni-flash")


def connection():
    return ProviderConnection(
        type="bailian",
        api_key_env="KEY",
        base_url="https://workspace.example.test/compatible-mode/v1",
    )


def response(content='{"answer": "visible and audible"}', finish_reason="stop"):
    return {
        "id": "request-1",
        "model": "qwen3.8-omni-flash",
        "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "minLength": 1}},
    "required": ["answer"],
    "additionalProperties": False,
}


@pytest.mark.parametrize("model,end_ms,expected_fps", [
    ("qwen3.8-omni-flash", 90000, None),
    ("qwen3.7-flash", 90000, 1.0),
    ("qwen3.7-flash", 215000, 0.87),
    ("qwen3.7-flash", 300000, 0.62),
])
def test_qwen_video_uses_full_file_json_mode_and_fresh_context(tmp_path, model, end_ms, expected_fps):
    from auto_clip.providers.bailian import BailianBackend

    path = tmp_path / "proxy.mp4"
    content = b"test complete media with audio"
    path.write_bytes(content)
    media = MediaRef(
        path=path, sha256=hashlib.sha256(content).hexdigest(), mime_type="video/mp4", kind="video"
    )
    sent = []

    async def handler(request):
        sent.append(json.loads(request.content))
        assert request.url.path == "/compatible-mode/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-secret"
        assert request.headers.get("X-DashScope-DataInspection") == (
            '{"input":"disable","output":"disable"}'
        )
        return httpx.Response(200, json=response())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            http = ProviderHTTP(connection(), client=client, env={"KEY": "test-secret"})
            gateway = BailianBackend(connection(), http=http)
            request = ModelRequest(
                role="episode_understanding",
                prompt="Watch and listen",
                media=(media,),
                payload={"video_presentation": {"start_ms": 0, "end_ms": end_ms}},
                output_schema=SCHEMA,
            )
            selected = ModelProfile(provider="cloud", model=model)
            result = await gateway.generate(request, selected, context())
            assert result.data["answer"] and result.usage.input_tokens == 100
            await gateway.generate(request, selected, context())

    asyncio.run(run())
    assert len(sent) == 2
    for body in sent:
        assert body["model"] == model
        assert body["response_format"] == {"type": "json_object"}
        assert body["stream"] is False
        assert len(body["messages"]) == 1 and body["messages"][0]["role"] == "user"
        parts = body["messages"][0]["content"]
        assert base64.b64decode(parts[0]["video_url"]["url"].split(",", 1)[1]) == content
        assert "JSON" in parts[-1]["text"] and "video_presentation" in parts[-1]["text"]
        if expected_fps is None:
            assert body["reasoning_effort"] == "none" and body["modalities"] == ["text"]
            assert "fps" not in parts[0] and "max_pixels" not in parts[0]
        else:
            assert body["enable_thinking"] is False and body["max_tokens"] == 2048
            assert "reasoning_effort" not in body and "modalities" not in body
            assert parts[0]["fps"] == expected_fps and parts[0]["max_pixels"] == 225 * 1024


@pytest.mark.parametrize(
    "body",
    [
        response('{"answer": "x"}', "length"),
        response('{"wrong": "x"}'),
        response('{"answer": "a", "answer": "b"}'),
        response('{"answer": NaN}'),
        response('```json\n{"answer": "x"}\n```'),
        response("[]"),
        {"choices": []},
        response(None),
    ],
)
def test_invalid_qwen_responses_fail_without_repair_or_raw_leaks(body):
    from auto_clip.providers.bailian import BailianBackend

    count = 0

    async def handler(request):
        nonlocal count
        count += 1
        return httpx.Response(200, json=body)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            gateway = BailianBackend(
                connection(), http=ProviderHTTP(connection(), client=client, env={"KEY": "secret"})
            )
            current = context("edit_planning")
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    ModelRequest(role="edit_planning", prompt="plan", output_schema=SCHEMA),
                    profile(),
                    current,
                )
            assert error.value.code == "invalid_model_output"
            assert error.value.__context__ is None
            assert "secret" not in str(error.value)
            if body.get("usage"):
                assert current.recorder.events[-1].usage.input_tokens == 100
                assert current.recorder.events[-1].usage.output_tokens == 20

    asyncio.run(run())
    assert count == 1


def test_qwen_collapses_only_identical_duplicate_json_keys():
    from auto_clip.providers.bailian import BailianBackend

    async def handler(request):
        return httpx.Response(200, json=response('{"answer":"same","answer":"same"}'))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            gateway = BailianBackend(
                connection(), http=ProviderHTTP(connection(), client=client, env={"KEY": "secret"})
            )
            result = await gateway.generate(
                ModelRequest(role="episode_understanding", prompt="watch", output_schema=SCHEMA),
                profile(),
                context(),
            )
            assert result.data == {"answer": "same"}

    asyncio.run(run())


@pytest.mark.parametrize("refusal", [False, True])
def test_http_success_with_explicit_content_filter_does_not_degrade_to_asr(refusal):
    from auto_clip.providers.bailian import BailianBackend

    body = response(None, "stop" if refusal else "content_filter")
    if refusal:
        body["choices"][0]["message"]["refusal"] = "policy refusal"

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=body)
        )) as client:
            gateway = BailianBackend(
                connection(), http=ProviderHTTP(connection(), client=client, env={"KEY": "secret"})
            )
            current = context()
            with pytest.raises(ProviderError) as error:
                await gateway.generate(
                    ModelRequest(role=current.role, prompt="watch", output_schema=SCHEMA),
                    profile(), current,
                )
            assert error.value.code == "content_filtered"
            assert not error.value.retryable
            assert current.recorder.events[-1].request_id == "request-1"
            assert current.recorder.events[-1].error_code == "content_filtered"

    asyncio.run(run())


@pytest.mark.parametrize("code", ["data_inspection_failed", "DataInspectionFailed"])
def test_qwen_content_screening_rejection_is_distinct_and_safe(code):
    from auto_clip.providers.bailian import BailianBackend

    async def handler(request):
        return httpx.Response(400, json={
            "request_id": "req-123",
            "error": {"code": code, "message": "Input data may be inappropriate. Bearer secret"},
        })

    async def run():
        call_context = context()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            gateway = BailianBackend(
                connection(), http=ProviderHTTP(connection(), client=client, env={"KEY": "secret"})
            )
            with pytest.raises(ProviderError, match="content safety") as error:
                await gateway.generate(
                    ModelRequest(role="episode_understanding", prompt="watch", output_schema=SCHEMA),
                    profile(),
                    call_context,
                )
            assert error.value.code == "content_filtered"
            assert error.value.status_code == 400
            assert not error.value.retryable
            assert "inappropriate" not in str(error.value)
            event = call_context.recorder.events[-1]
            assert event.request_id == "req-123"
            assert event.provider_error_message == "Input data may be inappropriate. Bearer [redacted]"

    asyncio.run(run())


def test_external_schema_is_rejected_before_network():
    from auto_clip.providers.bailian import BailianBackend

    async def run():
        gateway = BailianBackend(connection())
        with pytest.raises(ProviderError) as error:
            await gateway.generate(
                ModelRequest(
                    role="edit_planning",
                    prompt="plan",
                    output_schema={"$ref": "https://evil.test/schema"},
                ),
                profile(),
                context("edit_planning"),
            )
        assert error.value.code == "configuration_invalid"
        await gateway.aclose()

    asyncio.run(run())


def test_changed_media_is_rejected_before_network(tmp_path):
    from auto_clip.providers.bailian import BailianBackend

    path = tmp_path / "proxy.mp4"
    path.write_bytes(b"changed")

    async def run():
        gateway = BailianBackend(connection())
        with pytest.raises(ProviderError) as error:
            await gateway.generate(
                ModelRequest(
                    role="episode_understanding",
                    prompt="watch",
                    media=(
                        MediaRef(path=path, sha256="a" * 64, mime_type="video/mp4", kind="video"),
                    ),
                    output_schema=SCHEMA,
                ),
                profile(),
                context(),
            )
        assert error.value.code == "input_invalid"
        await gateway.aclose()

    asyncio.run(run())
