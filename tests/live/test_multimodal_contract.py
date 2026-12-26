"""Paid audio-video smoke contract, explicitly opted in with real local material.

Set AUTO_CLIP_LIVE=1, AUTO_CLIP_LIVE_CONFIG, AUTO_CLIP_LIVE_VIDEO and
AUTO_CLIP_LIVE_PROFILES to two comma-separated profile IDs from that config.
Credentials come only from the config's environment references. Optional
AUTO_CLIP_LIVE_EXPECT_AUDIO/VISUAL are known substrings for fixture assertions.
This verifies service transport/schema, not general narrative quality.
"""

import asyncio
import hashlib
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from auto_clip.config import ConfigError, load_config, validate_role
from auto_clip.models import MediaRef
from auto_clip.providers.base import CallContext, ModelRequest
from auto_clip.providers.gemini import GeminiBackend

pytestmark = pytest.mark.live


class Recorder:
    def __init__(self):
        self.events = []

    async def record(self, event):
        self.events.append(event)


def test_two_configured_models_accept_real_audio_video_and_json():
    if os.environ.get("AUTO_CLIP_LIVE") != "1":
        pytest.skip("Paid Gemini contract requires AUTO_CLIP_LIVE=1")
    config_path = os.environ.get("AUTO_CLIP_LIVE_CONFIG")
    video_path = os.environ.get("AUTO_CLIP_LIVE_VIDEO")
    names = os.environ.get("AUTO_CLIP_LIVE_PROFILES", "").split(",")
    names = [name.strip() for name in names if name.strip()]
    if not config_path or not video_path or len(names) != 2:
        pytest.skip("Set a real config, audio-video path, and two configured Gemini profile IDs")
    path = Path(video_path)
    if not path.is_file() or not Path(config_path).is_file():
        pytest.skip("Configured live fixture or YAML file is absent")
    try:
        config = load_config(Path(config_path))
    except ConfigError as error:
        if "selected credential is missing or blank" in str(error):
            pytest.skip("Selected live credentials are unavailable")
        raise
    assert all(name in config.profiles for name in names), "Live profiles must exist in YAML"
    profiles = [config.profiles[name] for name in names]
    assert len({item.model for item in profiles}) == 2, "Live comparison requires distinct models"
    for selected in profiles:
        connection = config.providers[selected.provider]
        validate_role(connection, selected, "episode_understanding")
        if not os.environ.get(connection.api_key_env, "").strip():
            pytest.skip("A selected Gemini credential is unavailable")
    import av

    with av.open(str(path)) as container:
        assert container.streams.video and container.streams.audio, (
            "Fixture needs video and audio streams"
        )
        assert next(container.decode(video=0), None) is not None, "Video fixture must decode"
    with av.open(str(path)) as container:
        assert next(container.decode(audio=0), None) is not None, "Audio fixture must decode"
    media = MediaRef(
        path=path,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        mime_type="video/quicktime" if path.suffix.lower() == ".mov" else "video/mp4",
        kind="video",
    )
    schema = {
        "type": "object",
        "properties": {
            "visual_description": {"type": "string", "minLength": 1},
            "audio_description": {"type": "string", "minLength": 1},
            "heard_words": {"type": "string"},
        },
        "required": ["visual_description", "audio_description", "heard_words"],
        "additionalProperties": False,
    }

    async def run():
        for index, selected in enumerate(profiles):
            gateway = GeminiBackend(config.providers[selected.provider])
            recorder = Recorder()
            context = CallContext(
                job_id="live-multimodal",
                logical_call_id=f"live-{index}",
                deadline_at=datetime.now(UTC) + timedelta(seconds=600),
                role="episode_understanding",
                recorder=recorder,
            )
            try:
                result = await gateway.generate(
                    ModelRequest(
                        role="episode_understanding",
                        prompt="Describe visible actions and separately describe sounds you actually hear. "
                        "Transcribe a short audible phrase in heard_words; use empty string if no speech. "
                        "Do not infer sound or speech from captions.",
                        media=(media,),
                        output_schema=schema,
                    ),
                    selected,
                    context,
                )
            finally:
                await gateway.http.aclose()
            assert result.configured_model == selected.model
            assert result.data["visual_description"] and result.data["audio_description"]
            if expected := os.environ.get("AUTO_CLIP_LIVE_EXPECT_AUDIO"):
                assert expected.casefold() in result.data["heard_words"].casefold()
            if expected := os.environ.get("AUTO_CLIP_LIVE_EXPECT_VISUAL"):
                assert expected.casefold() in result.data["visual_description"].casefold()
            assert any(event.phase == "upload" for event in recorder.events)
            assert any(event.phase == "generate" for event in recorder.events)

    asyncio.run(run())
