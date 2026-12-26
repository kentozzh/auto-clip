"""Opt-in paid Deepgram contract check using a caller-supplied spoken WAV.

Set AUTO_CLIP_LIVE=1, AUTO_CLIP_LIVE_CONFIG, AUTO_CLIP_LIVE_AUDIO, and the
credential environment variables selected by that configuration. This never
downloads audio or substitutes a fake service for the actual endpoint.
"""

import asyncio
import hashlib
import os
import wave
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from auto_clip.config import ConfigError, load_config
from auto_clip.models import PreparedAudio
from auto_clip.providers.base import CallContext

pytestmark = pytest.mark.live


def test_live_deepgram_word_and_utterance_contract():
    if os.environ.get("AUTO_CLIP_LIVE") != "1":
        pytest.skip("Real ASR API check disabled; set AUTO_CLIP_LIVE=1 explicitly")
    config_name = os.environ.get("AUTO_CLIP_LIVE_CONFIG")
    audio_name = os.environ.get("AUTO_CLIP_LIVE_AUDIO")
    if not config_name or not audio_name:
        pytest.skip("Live ASR requires AUTO_CLIP_LIVE_CONFIG and AUTO_CLIP_LIVE_AUDIO")
    config_path, audio_path = Path(config_name), Path(audio_name)
    if not config_path.is_file() or not audio_path.is_file():
        pytest.skip("Configured live YAML and spoken WAV files must exist")
    try:
        config = load_config(config_path)
    except ConfigError as error:
        if "credential is missing or blank" in str(error):
            pytest.skip("Live configuration has missing selected API credentials")
        raise
    profile = config.profiles[config.roles["asr"]]
    connection = config.providers[profile.provider]
    with wave.open(str(audio_path), "rb") as wav:
        sample_rate, channels = wav.getframerate(), wav.getnchannels()
        assert wav.getnframes() > 0, "Live ASR fixture must contain spoken audio"
    audio = PreparedAudio(
        path=audio_path,
        sha256=hashlib.sha256(audio_path.read_bytes()).hexdigest(),
        sample_rate=sample_rate,
        channels=channels,
        offset_ms=0,
    )
    events = []

    class Recorder:
        async def record(self, event):
            events.append(event)

    context = CallContext(
        job_id="live-asr-contract",
        logical_call_id="live-asr-1",
        role="asr",
        deadline_at=datetime.now(UTC) + timedelta(seconds=config.execution.job_timeout_s),
        recorder=Recorder(),
    )

    async def call():
        import httpx

        from auto_clip.providers.deepgram import DeepgramBackend
        from auto_clip.providers.http import ProviderHTTP

        async with httpx.AsyncClient() as client:
            backend = DeepgramBackend(connection, http=ProviderHTTP(connection, client=client))
            return await backend.transcribe(audio, profile, context)

    result = asyncio.run(call())
    transcript = result.data
    assert result.configured_model == profile.model
    assert result.request_id
    assert result.reported_model_version != "unknown"
    assert result.usage.audio_seconds is not None and result.usage.audio_seconds > 0
    assert transcript.words and transcript.utterances, "Use a WAV with intelligible English speech"
    assert transcript.speaker_ids
    assert all(word.start_ms < word.end_ms and word.speaker_id for word in transcript.words)
    assert [word.start_ms for word in transcript.words] == sorted(
        word.start_ms for word in transcript.words
    )
    known_ids = {word.word_id for word in transcript.words}
    assert {word_id for u in transcript.utterances for word_id in u.word_ids} == known_ids
    assert events
