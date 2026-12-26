"""Offline tests at the real HTTP boundary; no vendor SDK or network required."""

import asyncio
import hashlib
import importlib
import json
import time
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from auto_clip.config import ConfigError, ModelProfile, ProviderConnection
from auto_clip.models import PreparedAudio
from auto_clip.providers.base import CallContext, ProviderError


class MemoryRecorder:
    def __init__(self):
        self.events = []

    async def record(self, event):
        self.events.append(event)


class FixedClock:
    def utc_now(self):
        return datetime(2026, 11, 16, tzinfo=UTC)

    async def sleep(self, seconds):
        raise AssertionError("The adapter must never schedule its own retry")


@pytest.fixture
def prepared_audio(tmp_path):
    path = tmp_path / "prepared.wav"
    payload = b"RIFF-test-audio-payload"
    path.write_bytes(payload)
    return PreparedAudio(
        path=path,
        sha256=hashlib.sha256(payload).hexdigest(),
        sample_rate=16000,
        channels=1,
        offset_ms=125,
    )


@pytest.fixture
def response_payload():
    words = [
        {
            "word": "twenty",
            "punctuated_word": "20",
            "start": 0.1001,
            "end": 0.3011,
            "confidence": 0.98,
            "speaker": 0,
            "speaker_confidence": 0.99,
        },
        {
            "word": "no",
            "punctuated_word": "No!",
            "start": 0.2501,
            "end": 0.5001,
            "confidence": 0.97,
            "speaker": 1,
            "speaker_confidence": 0.98,
        },
    ]
    return {
        "metadata": {
            "request_id": "dg-request-1",
            "duration": 1.75,
            "channels": 1,
            "models": ["model-uuid"],
            "model_info": {
                "model-uuid": {"name": "nova-model", "version": "2026-10-build", "arch": "nova-3"}
            },
            "diarize_info": {"arch": "v2", "model_uuid": "diarizer-uuid"},
        },
        "results": {
            "channels": [
                {"alternatives": [{"transcript": "20 No!", "confidence": 0.98, "words": words}]}
            ],
            "utterances": [
                {
                    "id": "unstable-vendor-id-a",
                    "start": 0.1001,
                    "end": 0.3011,
                    "confidence": 0.98,
                    "channel": 0,
                    "speaker": 0,
                    "transcript": "20",
                    "words": [deepcopy(words[0])],
                },
                {
                    "id": "unstable-vendor-id-b",
                    "start": 0.2501,
                    "end": 0.5001,
                    "confidence": 0.97,
                    "channel": 0,
                    "speaker": 1,
                    "transcript": "No!",
                    "words": [deepcopy(words[1])],
                },
            ],
        },
    }


def settings():
    connection = ProviderConnection(
        type="deepgram",
        api_key_env="SELECTED_DG_KEY",
        base_url="https://speech.example.test/proxy",
        request_timeout_s=29,
    )
    profile = ModelProfile(provider="speech", model="nova-3")
    recorder = MemoryRecorder()
    context = CallContext(
        job_id="job-1",
        logical_call_id="asr-1",
        role="asr",
        recorder=recorder,
        deadline_at=FixedClock().utc_now() + timedelta(seconds=60),
    )
    return connection, profile, context


def test_current_policy_keeps_other_utterance_after_bad_asr_row(prepared_audio, response_payload):
    from dataclasses import replace

    response_payload["results"]["utterances"][1]["end"] = 0.24
    current = replace(settings()[2], allow_partial_asr=True)
    result, _, _ = asyncio.run(invoke(prepared_audio, response_payload, context=current))
    assert [item.text for item in result.data.utterances] == ["20"]
    assert result.data.diagnostics[0].code == "asr_segment_rejected"


async def invoke(
    audio,
    payload,
    *,
    response=None,
    context=None,
    profile=None,
    connection=None,
    env=None,
    seen_requests=None,
):
    connection_default, profile_default, context_default = settings()
    connection = connection or connection_default
    profile = profile or profile_default
    context = context or context_default
    seen = seen_requests if seen_requests is not None else []

    def handler(request):
        seen.append(request)
        return response if response is not None else httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend_type = importlib.import_module("auto_clip.providers.deepgram").DeepgramBackend
        http_type = importlib.import_module("auto_clip.providers.http").ProviderHTTP
        http = http_type(
            connection,
            client=client,
            clock=FixedClock(),
            env=env if env is not None else {"SELECTED_DG_KEY": "private-dg-key"},
        )
        result = await backend_type(connection, http=http).transcribe(audio, profile, context)
    return result, seen, context.recorder.events


def test_configured_connection_and_model_are_used(prepared_audio, response_payload, caplog):
    result, requests, events = asyncio.run(invoke(prepared_audio, response_payload))
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url).split("?")[0] == "https://speech.example.test/proxy/v1/listen"
    assert dict(request.url.params) == {
        "model": "nova-3",
        "language": "en",
        "punctuate": "true",
        "utterances": "true",
        "diarize_model": "v2",
    }
    assert request.headers["authorization"] == "Token private-dg-key"
    assert request.headers["content-type"] == "audio/wav"
    assert request.content == prepared_audio.path.read_bytes()
    assert request.extensions["timeout"]["read"] <= 29
    assert "private-dg-key" not in str(request.url)
    assert "private-dg-key" not in caplog.text + repr(events) + repr(result)
    assert result.configured_model == "nova-3"
    assert result.reported_model_version == "2026-10-build"
    assert result.request_id == "dg-request-1"
    assert result.usage.audio_seconds == 1.75
    assert result.usage.input_tokens is None


def test_word_offsets_numbers_and_overlapping_utterances(prepared_audio, response_payload):
    result, _, _ = asyncio.run(invoke(prepared_audio, response_payload))
    transcript = result.data
    assert [(w.start_ms, w.end_ms) for w in transcript.words] == [(225, 427), (375, 626)]
    assert [(w.raw_text, w.display_text) for w in transcript.words] == [
        ("twenty", "20"),
        ("no", "No!"),
    ]
    assert [(u.start_ms, u.end_ms) for u in transcript.utterances] == [(225, 427), (375, 626)]
    assert len(transcript.speaker_ids) == 2
    assert transcript.words[0].speaker_id != transcript.words[1].speaker_id
    for word, utterance in zip(transcript.words, transcript.utterances, strict=True):
        assert utterance.word_ids == (word.word_id,)
        assert word.utterance_id == utterance.utterance_id
        assert word.speaker_id == utterance.speaker_id
    response_payload["metadata"]["request_id"] = "different-request"
    response_payload["results"]["utterances"][0]["id"] = "different-vendor-uuid"
    again, _, _ = asyncio.run(invoke(prepared_audio, response_payload))
    assert again.data == transcript


@pytest.mark.parametrize("location", ["alternative", "utterance", "both"])
def test_untimed_dialogue_in_transcript_text_is_rejected(
    prepared_audio,
    response_payload,
    location,
):
    alternative = response_payload["results"]["channels"][0]["alternatives"][0]
    utterance = response_payload["results"]["utterances"][0]
    word = alternative["words"][0]
    word.update(word="hello", punctuated_word="Hello.")
    alternative.update(words=[word], transcript="Hello.")
    utterance.update(words=[deepcopy(word)], transcript="Hello.")
    response_payload["results"]["utterances"] = [utterance]
    if location in {"alternative", "both"}:
        alternative["transcript"] = "Hello. Do not leave me."
    if location in {"utterance", "both"}:
        utterance["transcript"] = "Hello. Do not leave me."
    with pytest.raises(ProviderError) as caught:
        asyncio.run(invoke(prepared_audio, response_payload))
    assert caught.value.code == "invalid_model_output"
    assert not caught.value.retryable


@pytest.mark.parametrize("transcript_text", ["20 Yes!", "No! 20", "No!", "20No"])
def test_transcript_text_must_match_the_timed_word_sequence(
    prepared_audio,
    response_payload,
    transcript_text,
):
    response_payload["results"]["channels"][0]["alternatives"][0]["transcript"] = transcript_text
    with pytest.raises(ProviderError) as caught:
        asyncio.run(invoke(prepared_audio, response_payload))
    assert caught.value.code == "invalid_model_output"


def test_raw_number_case_and_punctuation_variants_remain_supported(
    prepared_audio, response_payload
):
    response_payload["results"]["channels"][0]["alternatives"][0]["transcript"] = "Twenty — NO!"
    response_payload["results"]["utterances"][0]["transcript"] = "TWENTY."
    response_payload["results"]["utterances"][1]["transcript"] = '"no"'
    result, _, _ = asyncio.run(invoke(prepared_audio, response_payload))
    assert [(word.raw_text, word.display_text) for word in result.data.words] == [
        ("twenty", "20"),
        ("no", "No!"),
    ]
    assert result.data.utterances[0].end_ms > result.data.utterances[1].start_ms


def test_empty_transcript_has_explicit_reason_and_missing_metadata_is_not_fabricated(
    prepared_audio,
    response_payload,
):
    response_payload.pop("metadata")
    response_payload["results"] = {
        "channels": [{"alternatives": [{"transcript": "", "confidence": 0, "words": []}]}],
        "utterances": [],
    }
    result, _, _ = asyncio.run(invoke(prepared_audio, response_payload))
    assert result.data.words == result.data.utterances == ()
    assert result.data.empty_reason == "no_speech_detected"
    assert not result.data.trustworthy
    assert result.reported_model_version == "unknown"
    assert result.request_id is None
    assert result.usage.audio_seconds is None


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_start",
        "reversed_interval",
        "negative_start",
        "nan_start",
        "boolean_start",
        "missing_confidence",
        "missing_speaker",
        "out_of_order",
        "missing_utterances",
        "missing_utterance_word",
        "unknown_utterance_word",
        "utterance_excludes_word",
        "text_without_words",
        "missing_results",
    ],
)
def test_missing_or_invalid_timing_is_contract_error(prepared_audio, response_payload, mutation):
    words = response_payload["results"]["channels"][0]["alternatives"][0]["words"]
    utterances = response_payload["results"]["utterances"]
    if mutation == "missing_start":
        words[0].pop("start")
    elif mutation == "reversed_interval":
        words[0]["end"] = 0.01
    elif mutation == "negative_start":
        words[0]["start"] = -0.1
    elif mutation == "nan_start":
        words[0]["start"] = "NaN"
    elif mutation == "boolean_start":
        words[0]["start"] = True
    elif mutation == "missing_confidence":
        words[0].pop("confidence")
    elif mutation == "missing_speaker":
        words[0].pop("speaker")
    elif mutation == "out_of_order":
        words.reverse()
    elif mutation == "missing_utterances":
        response_payload["results"].pop("utterances")
    elif mutation == "missing_utterance_word":
        utterances.pop()
    elif mutation == "unknown_utterance_word":
        utterances[0]["words"][0]["word"] = "invented"
    elif mutation == "utterance_excludes_word":
        utterances[0]["start"] = 0.2
    elif mutation == "text_without_words":
        words.clear()
        utterances.clear()
    elif mutation == "missing_results":
        response_payload.pop("results")
    with pytest.raises(ProviderError) as caught:
        asyncio.run(invoke(prepared_audio, response_payload))
    assert caught.value.code in {"invalid_model_output", "transcript_unusable"}
    assert caught.value.stage == "asr"
    assert caught.value.retryable is False


def test_malformed_json_is_sanitized(prepared_audio, response_payload):
    with pytest.raises(ProviderError) as caught:
        asyncio.run(
            invoke(
                prepared_audio,
                response_payload,
                response=httpx.Response(200, text="private-dg-key not JSON"),
            )
        )
    assert caught.value.code == "invalid_model_output"
    assert "private-dg-key" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


@pytest.mark.parametrize(("status", "retryable"), [(429, True), (500, True), (401, False)])
def test_transport_error_is_classified_without_hidden_retry(
    prepared_audio,
    response_payload,
    status,
    retryable,
):
    seen = []
    with pytest.raises(ProviderError) as caught:
        asyncio.run(
            invoke(
                prepared_audio,
                response_payload,
                response=httpx.Response(status, text="private-dg-key secret error"),
                seen_requests=seen,
            )
        )
    assert caught.value.code == "provider_unavailable"
    assert caught.value.retryable is retryable
    assert "private-dg-key" not in str(caught.value)
    assert len(seen) == 1


def test_role_and_profile_are_validated_before_request(prepared_audio, response_payload):
    _, _, context = settings()
    seen = []
    with pytest.raises(ConfigError):
        asyncio.run(
            invoke(
                prepared_audio,
                response_payload,
                context=replace(context, role="clip_review"),
                seen_requests=seen,
            )
        )
    with pytest.raises(ConfigError):
        asyncio.run(
            invoke(
                prepared_audio,
                response_payload,
                profile=ModelProfile(
                    provider="vision",
                    model="gemini-3.8-flash",
                ),
                seen_requests=seen,
            )
        )
    assert seen == []


def test_changed_prepared_audio_is_rejected_before_upload(prepared_audio, response_payload):
    prepared_audio.path.write_bytes(b"changed-after-preparation")
    seen = []
    with pytest.raises(ProviderError) as caught:
        asyncio.run(invoke(prepared_audio, response_payload, seen_requests=seen))
    assert caught.value.code == "input_invalid"
    assert not caught.value.retryable
    assert seen == []


def test_decimal_timestamp_does_not_add_spurious_millisecond(prepared_audio, response_payload):
    for word in (
        response_payload["results"]["channels"][0]["alternatives"][0]["words"][0],
        response_payload["results"]["utterances"][0]["words"][0],
        response_payload["results"]["utterances"][0],
    ):
        word["end"] = 0.29
    response = httpx.Response(200, content=json.dumps(response_payload))
    result, _, _ = asyncio.run(invoke(prepared_audio, response_payload, response=response))
    assert result.data.words[0].end_ms == 415


def test_expired_deadline_prevents_request(prepared_audio, response_payload):
    _, _, context = settings()
    context = replace(context, deadline_at=FixedClock().utc_now() - timedelta(seconds=1))
    seen = []
    with pytest.raises(ProviderError) as caught:
        asyncio.run(invoke(prepared_audio, response_payload, context=context, seen_requests=seen))
    assert caught.value.code == "job_deadline_exceeded"
    assert seen == []


def test_credentials_are_read_per_call(prepared_audio, response_payload):
    async def run():
        connection, profile, context = settings()
        env = {"SELECTED_DG_KEY": "first-key"}
        authorizations = []

        def handler(request):
            authorizations.append(request.headers["authorization"])
            return httpx.Response(200, json=response_payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            backend_type = importlib.import_module("auto_clip.providers.deepgram").DeepgramBackend
            http_type = importlib.import_module("auto_clip.providers.http").ProviderHTTP
            backend = backend_type(
                connection,
                http=http_type(
                    connection,
                    client=client,
                    clock=FixedClock(),
                    env=env,
                ),
            )
            await backend.transcribe(prepared_audio, profile, context)
            env["SELECTED_DG_KEY"] = "rotated-key"
            await backend.transcribe(prepared_audio, profile, context)
        assert authorizations == ["Token first-key", "Token rotated-key"]

    asyncio.run(run())


def test_slow_audio_read_is_bounded_and_does_not_block_event_loop(prepared_audio, monkeypatch):
    from auto_clip.providers.deepgram import DeepgramBackend
    from auto_clip.providers.http import ProviderHTTP

    original_read = Path.read_bytes

    def slow_read(path):
        time.sleep(0.2)
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", slow_read)

    async def run():
        connection, profile, _ = settings()
        context = CallContext(
            "job",
            "read-timeout",
            datetime.now(UTC) + timedelta(seconds=0.04),
            "asr",
            MemoryRecorder(),
        )
        heartbeats = []

        async def heartbeat():
            await asyncio.sleep(0.005)
            heartbeats.append(True)

        def no_upload(request):
            pytest.fail("Expired audio read must never upload")

        async with httpx.AsyncClient(transport=httpx.MockTransport(no_upload)) as client:
            backend = DeepgramBackend(
                connection,
                http=ProviderHTTP(connection, client=client, env={"SELECTED_DG_KEY": "test-key"}),
            )
            ticker = asyncio.create_task(heartbeat())
            started = time.perf_counter()
            with pytest.raises(ProviderError) as caught:
                await backend.transcribe(prepared_audio, profile, context)
            elapsed = time.perf_counter() - started
            assert caught.value.code == "job_deadline_exceeded"
            assert elapsed < 0.12
            assert heartbeats == [True]
            await ticker

    asyncio.run(run())
