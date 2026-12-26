"""Explicit real local inference and paid Bailian audio-video smoke contracts."""

import asyncio
import hashlib
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from auto_clip.config import ModelProfile, freeze_config, load_config, resolve_profile
from auto_clip.models import MediaRef, PreparedAudio
from auto_clip.providers.base import CallContext, ModelRequest

pytestmark = pytest.mark.live


class Recorder:
    async def record(self, event):
        pass


def test_real_local_asr_on_generated_english_speech(tmp_path):
    if os.environ.get("AUTO_CLIP_LOCAL_ASR_LIVE") != "1":
        pytest.skip("Real local model check requires AUTO_CLIP_LOCAL_ASR_LIVE=1")
    from auto_clip.config import ProviderConnection
    from auto_clip.providers.local_whisper import LocalWhisperBackend
    from tests.fixtures.build_media import build_speech_media

    build_speech_media(tmp_path / "speech.mov")
    path = tmp_path / "synthetic-speech.wav"
    # The Windows speech fixture is resampled through the same production format.
    from auto_clip.media.timeline import run_tool

    deadline = datetime.now(UTC) + timedelta(seconds=300)
    prepared = tmp_path / "prepared.wav"
    run_tool(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", str(prepared)],
        deadline,
    )
    audio = PreparedAudio(
        path=prepared,
        sha256=hashlib.sha256(prepared.read_bytes()).hexdigest(),
        sample_rate=16000,
        channels=1,
        offset_ms=0,
    )
    profile = ModelProfile(
        provider="local",
        model="base.en",
        options={
            "model_path": os.environ.get(
                "AUTO_CLIP_LOCAL_MODEL", ".cache/models/faster-whisper-base.en"
            ),
            "device": "cpu",
            "compute_type": "int8",
        },
    )

    async def run():
        backend = LocalWhisperBackend(
            ProviderConnection(type="faster_whisper", max_concurrency=1, request_timeout_s=300)
        )
        try:
            return await backend.transcribe(
                audio, profile, CallContext("live", "local-asr", deadline, "asr", Recorder())
            )
        finally:
            await backend.aclose()

    result = asyncio.run(run())
    assert result.data.words and result.data.utterances
    text = " ".join(word.display_text for word in result.data.words).casefold()
    assert "truth" in text and "letter" in text
    assert not result.data.speaker_ids and all(
        word.speaker_id is None for word in result.data.words
    )
    assert result.reported_model_version != "unknown"


def test_real_bailian_understands_video_and_audible_words():
    if os.environ.get("AUTO_CLIP_BAILIAN_LIVE") != "1":
        pytest.skip("Paid Bailian check requires AUTO_CLIP_BAILIAN_LIVE=1")
    from auto_clip.providers.registry import ProviderRegistry

    path = Path(os.environ["AUTO_CLIP_LIVE_VIDEO"])
    snap = freeze_config(load_config(Path(os.environ["AUTO_CLIP_LIVE_CONFIG"])))
    profile = resolve_profile(snap, "episode_understanding")
    assert snap.config.providers[profile.provider].type == "bailian"
    media = MediaRef(
        path=path,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        mime_type="video/quicktime" if path.suffix.lower() == ".mov" else "video/mp4",
        kind="video",
    )
    expected = os.environ["AUTO_CLIP_LIVE_EXPECT_AUDIO"]
    schema = {
        "type": "object",
        "properties": {
            "visual_description": {"type": "string", "minLength": 1},
            "heard_words": {"type": "string", "minLength": 1},
        },
        "required": ["visual_description", "heard_words"],
        "additionalProperties": False,
    }

    async def run():
        registry = ProviderRegistry(snap)
        try:
            return await registry.resolve(profile, "episode_understanding").generate(
                ModelRequest(
                    role="episode_understanding",
                    prompt="Describe the visible actions and transcribe "
                    "an audible phrase. Listen to the audio; do not infer speech from captions.",
                    media=(media,),
                    output_schema=schema,
                ),
                profile,
                CallContext(
                    "live",
                    "bailian",
                    datetime.now(UTC) + timedelta(seconds=300),
                    "episode_understanding",
                    Recorder(),
                ),
            )
        finally:
            await registry.aclose()

    result = asyncio.run(run())
    assert expected.casefold() in result.data["heard_words"].casefold()
