import asyncio
import hashlib
import sys
import wave
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest

from auto_clip.config import ModelProfile, ProviderConnection
from auto_clip.models import PreparedAudio
from auto_clip.providers.base import CallContext, ProviderError


class Recorder:
    def __init__(self):
        self.events = []

    async def record(self, event):
        self.events.append(event)


def context(seconds=20):
    return CallContext(
        "job", "asr-1", datetime.now(UTC) + timedelta(seconds=seconds), "asr", Recorder()
    )


@pytest.mark.parametrize("device,available", [("cuda", True), ("cpu", True), ("cuda", False)])
def test_windows_worker_uses_project_cuda_as_fallback(monkeypatch, tmp_path, device, available):
    import os

    from auto_clip.providers import whisper_worker

    runtime = tmp_path / ".cache/cuda-whisper/bin"
    runtime.mkdir(parents=True)
    if available:
        (runtime / "cublas64_12.dll").touch()
    monkeypatch.setenv("PATH", "configured")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(whisper_worker, "__file__", str(tmp_path / "src/a/b/worker.py"))
    for _ in range(2):
        whisper_worker._configure_cuda(device)
    expected = ["configured", str(runtime)] if device == "cuda" and available else ["configured"]
    assert os.environ["PATH"].split(os.pathsep) == expected


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 16000)
    return PreparedAudio(
        path=path,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        sample_rate=16000,
        channels=1,
        offset_ms=125,
    )


@pytest.fixture
def profile(local_bailian_data):
    return ModelProfile.model_validate(local_bailian_data["profiles"]["speech"])


def raw_result():
    return {
        "duration": 1.0,
        "segments": [
            {
                "text": "Wait. Why?",
                "start": 0.1,
                "end": 0.7,
                "words": [
                    {"word": " Wait.", "start": 0.1001, "end": 0.3011, "probability": 0.98},
                    {"word": " Why?", "start": 0.4, "end": 0.7, "probability": 0.9},
                ],
            }
        ],
    }


def test_local_normalization_protects_words_and_never_fabricates_speakers():
    from auto_clip.providers.local_whisper import normalize_transcript

    result = normalize_transcript(raw_result(), offset_ms=125)
    assert result.words[0].start_ms == 225 and result.words[0].end_ms == 427
    assert result.utterances[0].word_ids == ("w000001", "w000002")
    assert result.utterances[0].text == "Wait. Why?"
    assert result.speaker_ids == () and all(word.speaker_id is None for word in result.words)
    assert result.trustworthy is False


def test_current_policy_keeps_valid_utterance_when_another_word_is_outside_audio():
    from auto_clip.providers.local_whisper import normalize_transcript

    raw = raw_result()
    raw["segments"].append({"text": "Bad", "words": [
        {"word": "Bad", "start": 0.9, "end": 12.0, "probability": 0.99},
    ]})
    parsed = normalize_transcript(raw, offset_ms=0, allow_partial=True)
    assert [utterance.text for utterance in parsed.utterances] == ["Wait. Why?"]
    assert parsed.diagnostics[0].code == "asr_segment_rejected"


@pytest.mark.parametrize(("point", "expected"), [
    (0.4, (525, 526)), (0.4002, (525, 526)), (1.0, (1124, 1125)),
])
def test_zero_duration_word_gets_minimal_bounded_interval(point, expected):
    from auto_clip.providers.local_whisper import normalize_transcript

    raw = raw_result()
    raw["segments"][0]["words"][1].update(start=point, end=point)
    transcript = normalize_transcript(raw, offset_ms=125)

    word = transcript.words[1]
    assert (word.start_ms, word.end_ms) == expected
    assert word.display_text == "Why?"
    assert word.word_id in transcript.utterances[0].word_ids


@pytest.mark.parametrize("case", [
    "untimed", "different_text", "nan", "out_of_bounds", "backward",
    "negative_span", "zero_out_of_bounds", "zero_backward", "zero_negative",
])
def test_invalid_local_transcript_is_rejected(case):
    from auto_clip.providers.local_whisper import normalize_transcript

    raw = deepcopy(raw_result())
    words = raw["segments"][0]["words"]
    if case == "untimed":
        words.clear()
    elif case == "different_text":
        raw["segments"][0]["text"] = "Wait. Why? Untimed extra words."
    elif case == "nan":
        words[0]["start"] = float("nan")
    elif case == "out_of_bounds":
        words[0]["end"] = 5.0
    elif case == "backward":
        words.reverse()
    elif case == "negative_span":
        words[1].update(start=0.6, end=0.59)
    elif case == "zero_out_of_bounds":
        words[1].update(start=1.01, end=1.01)
    elif case == "zero_backward":
        words[1].update(start=0.09, end=0.09)
    elif case == "zero_negative":
        words[0].update(start=-0.01, end=-0.01)
    with pytest.raises((ValueError, TypeError)):
        normalize_transcript(raw, offset_ms=0)


def test_empty_local_transcript_is_explicit():
    from auto_clip.providers.local_whisper import normalize_transcript

    result = normalize_transcript({"duration": 1.0, "segments": []}, offset_ms=0)
    assert result.empty_reason == "no_speech_detected"


def test_model_fingerprint_invalidation(local_bailian_data, write_config):
    from pathlib import Path

    from auto_clip.config import freeze_config, load_config
    from auto_clip.jobs.cache import perception_key

    snap = freeze_config(load_config(write_config(local_bailian_data), {"TEST_BAILIAN_KEY": "key"}))
    first = perception_key("a" * 64, snap)
    path = Path(local_bailian_data["profiles"]["speech"]["options"]["model_path"])
    (path / "model.bin").write_bytes(b"changed model")
    assert perception_key("a" * 64, snap) != first
    (path / "model.bin").unlink()
    with pytest.raises(ProviderError, match="model"):
        perception_key("a" * 64, snap)


def test_local_adapter_checks_audio_and_records_inference(audio, profile):
    from auto_clip.providers.local_whisper import LocalWhisperBackend

    calls = []

    class Worker:
        async def transcribe(self, payload):
            calls.append(payload)
            return raw_result()

        async def aclose(self):
            pass

    async def run():
        backend = LocalWhisperBackend(
            ProviderConnection(type="faster_whisper"), worker_factory=Worker
        )
        ctx = context()
        result = await backend.transcribe(audio, profile, ctx)
        assert result.data.words[0].start_ms == 225
        assert result.usage.audio_seconds == 1.0
        assert [event.event_type for event in ctx.recorder.events] == ["started", "succeeded"]
        audio.path.write_bytes(b"changed")
        with pytest.raises(ProviderError) as error:
            await backend.transcribe(audio, profile, context())
        assert error.value.code == "input_invalid"
        assert len(calls) == 1
        await backend.aclose()

    asyncio.run(run())


def test_native_worker_is_reused_then_killed_on_timeout(tmp_path):
    from auto_clip.providers.local_whisper import WhisperProcess

    script = tmp_path / "fake_worker.py"
    script.write_text(
        "import sys,json,time\nfor line in sys.stdin:\n"
        " data=json.loads(line)\n"
        ' if data.get("slow"): time.sleep(60)\n'
        ' print(json.dumps({"segments": [], "duration": 1.0}),flush=True)\n'
    )

    async def run():
        worker = WhisperProcess(command=[sys.executable, "-u", str(script)])
        assert (await worker.transcribe({}))["segments"] == []
        process = worker.process
        await worker.transcribe({})
        assert worker.process is process
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.1):
                await worker.transcribe({"slow": True})
        assert process.returncode is not None
        await worker.aclose()

    asyncio.run(run())


def test_slot_wait_and_inference_share_deadline(audio, profile):
    from auto_clip.providers.local_whisper import LocalWhisperBackend

    closed = []

    class Slow:
        async def transcribe(self, payload):
            await asyncio.sleep(60)

        async def aclose(self):
            closed.append(True)

    async def run():
        backend = LocalWhisperBackend(
            ProviderConnection(type="faster_whisper", max_concurrency=1), worker_factory=Slow
        )
        task = asyncio.create_task(backend.transcribe(audio, profile, context(10)))
        await asyncio.sleep(0.05)
        with pytest.raises(ProviderError) as error:
            await backend.transcribe(audio, profile, context(0.1))
        assert error.value.code == "job_deadline_exceeded"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed
        await backend.aclose()

    asyncio.run(run())
