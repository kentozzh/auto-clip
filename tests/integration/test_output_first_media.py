import asyncio
import hashlib
import json
import subprocess
import wave
from datetime import UTC, datetime, timedelta
from threading import Event

import pytest

from auto_clip.media.prepare import prepare_media
from auto_clip.media.timeline import MediaError
from auto_clip.models import BundleClipPolicy, InputAsset, InputEpisode
from tests.fixtures.build_media import build_media


@pytest.mark.parametrize("single_decode", [True, False])
def test_complete_source_uses_configured_duration_limit(tmp_path, single_decode):
    from auto_clip.media.prepare import SourceDurationError

    deadline = datetime.now(UTC) + timedelta(minutes=2)
    source = build_media(tmp_path / "long.mov", duration=600, fps=2)
    options = {"output_first": True, "proxy_max_bytes": 6_748_976, "single_decode": single_decode}
    media = prepare_media(
        source, tmp_path / "accepted", BundleClipPolicy(), deadline,
        max_source_duration_s=600, **options,
    )
    assert media.source.duration_ms == media.video_presentation.end_ms == 600_000
    assert media.proxy is not None
    assert media.audio is not None
    assert media.proxy.path.stat().st_size <= options["proxy_max_bytes"]

    with pytest.raises(SourceDurationError) as error:
        prepare_media(source, tmp_path / "rejected", BundleClipPolicy(), deadline, **options)
    assert error.value.code == "input_invalid"
    assert error.value.duration_ms == 600_000
    assert error.value.max_duration_ms == 300_000


def test_vision_accepts_only_small_leading_timestamp_overruns():
    from auto_clip.media.output_first import _observations
    from auto_clip.models import MsInterval

    entries = [
        {"start_ms": 0, "end_ms": 1000, "description": "Scene starts."},
        {"start_ms": 0, "end_ms": 150, "description": "Scene ends before picture."},
        {"start_ms": 100, "end_ms": 900, "description": "Starts too early."},
        {"start_ms": 140, "end_ms": 150, "description": "No picture in this interval."},
    ]
    clipped, warnings = _observations(
        {"observations": entries}, MsInterval(start_ms=46, end_ms=5000),
    )
    assert clipped[0].start_ms == 46 and clipped[0].end_ms == 1000
    assert warnings == ()
    clipped, warnings = _observations(
        {"observations": entries}, MsInterval(start_ms=151, end_ms=5000),
    )
    assert not clipped
    assert "observations[1]: start_ms precedes video presentation start" in warnings[2]
    assert "observations[3]: end_ms is at or before video presentation start" in warnings


def test_proxy_timecode_changes_pixels_and_preserves_source_clock(tmp_path):
    from auto_clip.media.timeline import decoded_clock, probe

    source = build_media(tmp_path / "source.mov", vfr=True, offset=True)
    deadline = datetime.now(UTC) + timedelta(minutes=2)
    policy = BundleClipPolicy()
    base = prepare_media(
        source, tmp_path / "base", policy, deadline, output_first=True,
        proxy_max_bytes=1_000_000,
    )
    marked = prepare_media(
        source, tmp_path / "marked", policy, deadline, output_first=True,
        proxy_max_bytes=1_000_000, proxy_timecode=True,
    )

    def video_clock(media):
        info = probe(media.proxy.path, deadline, "ffprobe")
        video = next(stream for stream in info["streams"] if stream["codec_type"] == "video")
        return decoded_clock(video, [f for f in info["frames"] if f["stream_index"] == video["index"]])

    def first_frame(media):
        return subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(media.proxy.path), "-frames:v", "1",
            "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1",
        ])

    assert video_clock(base) == video_clock(marked)
    assert marked.audio.sha256 == base.audio.sha256
    assert marked.proxy.path.stat().st_size <= 1_000_000
    assert max(first_frame(marked)) > max(first_frame(base)) + 30


@pytest.mark.parametrize("reject_timeline", [False, True])
def test_bounded_proxy_shares_the_source_decode_and_falls_back_on_timing_mismatch(
    tmp_path, monkeypatch, reject_timeline
):
    import auto_clip.media.prepare as preparation

    source = build_media(tmp_path / "source.mov", vfr=True, offset=True).resolve()
    deadline = datetime.now(UTC) + timedelta(minutes=2)
    policy = BundleClipPolicy()
    cap = 1_000_000
    legacy = prepare_media(
        source, tmp_path / "legacy", policy, deadline, output_first=True,
    )
    real_probe, real_tool = preparation.probe, preparation.run_tool
    source_probes = []
    audited_encodes = []
    published_audio = []

    def track_probe(path, *args):
        if path == source:
            source_probes.append(path)
        return real_probe(path, *args)

    def track_tool(argv, *args, **kwargs):
        result = real_tool(argv, *args, **kwargs)
        if argv[-3:] == ["-f", "framecrc", "pipe:1"]:
            audited_encodes.append(argv)
            assert sum(str(source) == argument for argument in argv) == 1
            if reject_timeline:
                return result[:result.rfind("\n", 0, len(result) - 1)] + "\n"
        return result

    monkeypatch.setattr(preparation, "probe", track_probe)
    monkeypatch.setattr(preparation, "run_tool", track_tool)
    media = prepare_media(
        source, tmp_path / "work", policy, deadline, output_first=True, proxy_max_bytes=cap,
        on_audio_ready=published_audio.append,
    )
    assert len(audited_encodes) == 1
    assert len(source_probes) == int(reject_timeline)
    assert media.timeline == legacy.timeline
    assert media.video_end == legacy.video_end
    assert media.source.duration_ms == legacy.source.duration_ms
    assert media.audio.sha256 == legacy.audio.sha256
    assert media.proxy.path.stat().st_size <= cap
    assert media.analysis_warnings == ()
    assert len(published_audio) == 1
    assert published_audio[0].path.read_bytes() == media.audio.path.read_bytes()
    if reject_timeline:
        assert published_audio[0].path != media.audio.path
    manifests = [
        json.loads((tmp_path / work / "media-manifest.json").read_text(encoding="utf-8"))
        for work in ("legacy", "work")
    ]
    for field in ("proxy_video_to_source", "proxy_video_end", "decoded_stream_ends"):
        assert manifests[0][field] == manifests[1][field]


@pytest.mark.parametrize(("duration", "expected_ms"), [(5, 10_000), (95, 180_000)])
def test_sources_render_and_decode_even_without_audio(tmp_path, duration, expected_ms):
    from auto_clip.editing.output_first import EditSource, compile_edits
    from auto_clip.media.render import render_bundle_clip
    from auto_clip.media.technical_review import check_bundle_technical

    deadline = datetime.now(UTC) + timedelta(minutes=2)
    policy = BundleClipPolicy()
    media = {}
    sources = []
    for index in (1, 3):
        path = build_media(tmp_path / f"ep-{index}.mov", duration=duration, audio=False, fps=25)
        item = prepare_media(path, tmp_path / f"work-{index}", policy, deadline, output_first=True)
        episode = InputEpisode(
            episode_id=f"ep-{index}",
            episode_index=index,
            asset=InputAsset.model_validate(
                item.source.model_dump(include=set(InputAsset.model_fields))
            ),
        )
        media[episode.episode_id] = item
        sources.append(EditSource(episode, item.timeline, item.video_end, item.video_presentation))
    plans, rejected = compile_edits(
        {
            "candidates": [
                {
                    "segments": [
                        {"episode_id": "ep-1", "start_ms": 0, "end_ms": duration * 1000},
                        {"episode_id": "ep-3", "start_ms": 0, "end_ms": duration * 1000},
                    ]
                }
            ]
        },
        sources,
        "a" * 64,
        max_segments=8,
        max_candidates=3,
    )
    assert not rejected
    clip = render_bundle_clip(
        media, plans[0], policy, tmp_path / "output", deadline, output_first=True
    )
    report = check_bundle_technical(clip, plans[0], media, policy, deadline, output_first=True)
    assert report.verdict == "pass", report.defects
    assert report.video_presentation.end_ms == expected_ms
    assert report.audio_presentation is not None
    if duration > 5:
        from auto_clip.media.timeline import sha256

        oversized = tmp_path / "oversized.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=s=16x16:r=10:d=180.1",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000",
                "-t",
                "180.1",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(oversized),
            ],
            check=True,
            capture_output=True,
        )
        forged = clip.model_copy(
            update={
                "media": clip.media.model_copy(
                    update={
                        "path": oversized,
                        "sha256": sha256(oversized, deadline),
                    }
                )
            }
        )
        failed = check_bundle_technical(
            forged, plans[0], media, policy, deadline, output_first=True
        )
        assert failed.verdict == "fail"
        assert any(
            check.name == "video_duration" and check.verdict == "fail" for check in failed.checks
        )


def test_failed_analysis_proxy_does_not_discard_source_clock_or_asr_audio(tmp_path, monkeypatch):
    import auto_clip.media.prepare as preparation

    deadline = datetime.now(UTC) + timedelta(minutes=2)
    source = build_media(tmp_path / "source.mov", duration=30)
    real_tool = preparation.run_tool

    def fail_proxy(args, deadline, **kwargs):
        if args[-1].endswith("proxy.mp4"):
            raise MediaError("media_failed", "proxy codec failed")
        return real_tool(args, deadline, **kwargs)

    monkeypatch.setattr(preparation, "run_tool", fail_proxy)
    media = prepare_media(
        source, tmp_path / "work", BundleClipPolicy(), deadline, output_first=True
    )
    assert media.proxy is None
    assert media.audio.path.is_file()
    assert media.video_presentation.end_ms == 30_000
    assert "proxy codec failed" in media.analysis_warnings[0]


@pytest.mark.parametrize("change_provisional_wav", [False, True])
def test_gpu_transcription_reads_early_wav_and_replaces_stale_result(
    tmp_path, monkeypatch, local_bailian_data, change_provisional_wav
):
    import auto_clip.media.prepare as preparation
    from auto_clip.config import AppConfig, freeze_config
    from auto_clip.jobs.runner import _MeteredRegistry
    from auto_clip.media.output_first import perceive_output_episode
    from auto_clip.models import Transcript
    from auto_clip.providers.base import CallResult
    from auto_clip.providers.registry import ProviderRegistry

    local_bailian_data["profiles"]["speech"]["options"].update(device="cuda", compute_type="float16")
    local_bailian_data["providers"]["local"]["max_retries"] = 0
    snapshot = freeze_config(AppConfig.model_validate(local_bailian_data))
    source = build_media(tmp_path / "source.mov", duration=4)
    episode = InputEpisode(
        episode_id="ep-1",
        episode_index=1,
        asset=InputAsset(
            asset_id="test-source", path=source, original_name=source.name,
            size_bytes=source.stat().st_size, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        ),
    )
    asr_started = Event()
    asr_reads = []
    real_tool = preparation.run_tool

    def wait_for_asr_before_encoding(args, deadline, **kwargs):
        if any(arg.endswith("proxy.mp4") for arg in args):
            assert asr_started.wait(3), "GPU ASR did not receive the WAV before proxy encoding"
        return real_tool(args, deadline, **kwargs)

    monkeypatch.setattr(preparation, "run_tool", wait_for_asr_before_encoding)
    if change_provisional_wav:
        real_packets = preparation._probe_source_packets

        def change_last_video_duration(*args):
            info = real_packets(*args)
            video, = [s for s in info["streams"] if s["codec_type"] == "video"]
            frame = [f for f in info["frames"] if f["stream_index"] == video["index"]][-1]
            frame["duration"] *= 2
            return info

        monkeypatch.setattr(preparation, "_probe_source_packets", change_last_video_duration)

    class Speech:
        async def transcribe(self, audio, profile, context):
            with wave.open(str(audio.path), "rb") as wav:
                assert wav.getframerate() == 16_000
                asr_reads.append((context.attempt_no, wav.getnframes()))
            asr_started.set()
            return CallResult(data=Transcript(empty_reason="no_speech"), configured_model=profile.model)

    class Vision:
        async def generate(self, request, profile, context):
            assert request.media[0].path.is_file()
            return CallResult(data={"observations": []}, configured_model=profile.model)

    class Budget:
        def __init__(self):
            self.attempts = {}

        def reserve(self, kind, key):
            assert key == {"asr": "ep-1:asr", "understanding": "ep-1:understand"}[kind]

        def next_transport_attempt(self, key, *, max_attempts):
            attempt = self.attempts.get(key, 0) + 1
            assert attempt <= max_attempts
            self.attempts[key] = attempt
            return attempt

    async def perceive():
        registry = ProviderRegistry(snapshot, factories={
            "faster_whisper": lambda *_: Speech(), "bailian": lambda *_: Vision(),
        })
        return await perceive_output_episode(
            episode, BundleClipPolicy(), snapshot, _MeteredRegistry(registry, snapshot, Budget()),
            datetime.now(UTC) + timedelta(seconds=30), work_dir=tmp_path / "work",
            job_id="job", recorder=None,
        )

    result = asyncio.run(perceive())
    assert result.media.audio.path.is_file()
    assert result.media.proxy.path.is_file()
    assert result.diagnostics == ()
    assert asr_reads == ([(1, 65_600), (2, 64_000)] if change_provisional_wav else [(1, 64_000)])


def test_mutated_source_identity_is_rejected_before_media_validation(tmp_path):
    path = tmp_path / "emptied.mp4"
    path.write_bytes(b"")
    deadline = datetime.now(UTC) + timedelta(seconds=10)
    with pytest.raises(MediaError) as exc:
        prepare_media(
            path,
            tmp_path / "work",
            BundleClipPolicy(),
            deadline,
            output_first=True,
            expected_source_hash="a" * 64,
        )
    assert exc.value.code == "source_identity_changed"
