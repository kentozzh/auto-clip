"""Real media preparation into native adapter transports (offline HTTP boundary)."""

import asyncio
import hashlib
import io
import json
import wave
from datetime import UTC, datetime, timedelta

import httpx

from auto_clip.config import freeze_config, load_config, resolve_profile
from auto_clip.media.prepare import prepare_media
from auto_clip.models import ClipPolicy
from auto_clip.providers.base import CallContext, ModelRequest
from auto_clip.providers.deepgram import DeepgramBackend
from auto_clip.providers.gemini import GeminiBackend
from auto_clip.providers.http import ProviderHTTP
from auto_clip.providers.registry import ProviderRegistry
from tests.fixtures.build_media import build_media


def test_prepared_media_reaches_configured_native_adapters(
    tmp_path, config_data, write_config, credentials
):
    deadline = datetime.now(UTC) + timedelta(seconds=90)
    media = prepare_media(
        build_media(tmp_path / "source.mov", offset=True), tmp_path / "work", ClipPolicy(), deadline
    )
    config_data["roles"]["episode_understanding"] = "editor_fast"
    credentials["TEST_ALT_KEY"] = "integration-placeholder"
    snapshot = freeze_config(load_config(write_config(config_data), credentials))
    seen = []
    word = {
        "word": "hello",
        "punctuated_word": "Hello.",
        "start": 4.0,
        "end": 4.5,
        "confidence": 0.9,
        "speaker": 0,
    }
    transcript = {
        "metadata": {"duration": 32},
        "results": {
            "channels": [{"alternatives": [{"transcript": "Hello.", "words": [word]}]}],
            "utterances": [
                {
                    "start": 4.0,
                    "end": 4.5,
                    "transcript": "Hello.",
                    "speaker": 0,
                    "channel": 0,
                    "words": [word],
                }
            ],
        },
    }
    upload_origin = "https://gateway.example.test"

    def handler(request):
        seen.append((request.method, str(request.url)))
        if request.url.path.endswith("/v1/listen"):
            assert hashlib.sha256(request.content).hexdigest() == media.audio.sha256
            with wave.open(io.BytesIO(request.content), "rb") as wav:
                assert (wav.getframerate(), wav.getnchannels()) == (16000, 1)
                assert wav.getnframes() == 32 * 16000
            assert request.url.params["model"] == "nova-3"
            return httpx.Response(200, json=transcript)
        if request.url.path.endswith("/upload/v1beta/files"):
            return httpx.Response(200, headers={"x-goog-upload-url": upload_origin + "/session"})
        if request.url.path == "/session":
            assert hashlib.sha256(request.content).hexdigest() == media.proxy.sha256
            return httpx.Response(
                200,
                json={
                    "file": {
                        "name": "files/integration",
                        "uri": upload_origin + "/v1beta/files/integration",
                        "state": "ACTIVE",
                        "mimeType": "video/mp4",
                        "expirationTime": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
                    }
                },
            )
        if request.url.path.endswith(":generateContent"):
            assert "gemini-3.5-flash-lite" in request.url.path
            body = json.loads(request.content)
            assert any(
                part.get("fileData", {}).get("mimeType") == "video/mp4"
                for part in body["contents"][0]["parts"]
            )
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {"parts": [{"text": '{"summary":"transport contract"}'}]},
                        }
                    ]
                },
            )
        assert request.method == "DELETE"
        return httpx.Response(200, json={})

    class Recorder:
        async def record(self, event):
            pass

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:

            def factory(backend):
                return lambda connection, profile: backend(
                    connection, http=ProviderHTTP(connection, client=client, env=credentials)
                )

            registry = ProviderRegistry(
                snapshot,
                factories={"deepgram": factory(DeepgramBackend), "gemini": factory(GeminiBackend)},
            )
            asr_profile = resolve_profile(snapshot, "asr")
            asr_context = CallContext("job", "asr1", deadline, "asr", Recorder())
            result = await registry.resolve(asr_profile, "asr").transcribe(
                media.audio, asr_profile, asr_context
            )
            assert result.data.words[0].start_ms == 4000
            role = "episode_understanding"
            profile = resolve_profile(snapshot, role)
            result = await registry.resolve(profile, role).generate(
                ModelRequest(
                    role=role,
                    prompt="Transport integration only",
                    media=(media.proxy,),
                    output_schema={
                        "type": "object",
                        "properties": {"summary": {"type": "string"}},
                        "required": ["summary"],
                    },
                ),
                profile,
                CallContext("job", "understand1", deadline, role, Recorder()),
            )
            assert result.configured_model == "gemini-3.5-flash-lite"

    asyncio.run(run())
    assert len(seen) == 5  # ASR, upload start/data, one generation, cleanup.
