import asyncio
import hashlib
import importlib
import itertools
import json
import subprocess
import sys
import threading
import time
import wave
from array import array
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path

import pytest

from auto_clip.models import ClipPolicy
from tests.fixtures.build_media import (
    build_audio_discontinuity,
    build_media,
    build_speech_media,
    corrupt_video_timestamps,
    extend_last_video_frame,
)


def deadline():
    return datetime.now(UTC) + timedelta(seconds=90)


def test_media_tool_stops_soon_after_worker_cancellation_signal():
    from auto_clip.media.timeline import MediaError, media_cancel_scope, run_tool

    async def exercise():
        cancel = threading.Event()
        with media_cancel_scope(cancel):
            task = asyncio.create_task(
                asyncio.to_thread(
                    run_tool,
                    [sys.executable, "-c", "import time; time.sleep(20)"],
                    datetime.now(UTC) + timedelta(seconds=5),
                )
            )
            await asyncio.sleep(0.2)
            cancel.set()
            with pytest.raises(MediaError, match="cancelled"):
                await asyncio.wait_for(task, timeout=2)

    asyncio.run(exercise())


def media_api():
    # An explicit assertion makes the initial RED about the missing feature.
    assert importlib.util.find_spec("auto_clip.media"), "media preparation is not implemented"
    return importlib.import_module("auto_clip.media.prepare")


def rational(value):
    return Fraction(value.numerator, value.denominator)


@pytest.mark.parametrize("vfr,offset", [(False, False), (True, False), (True, True)])
def test_common_timeline_preserves_offsets_and_vfr(tmp_path, vfr, offset):
    api = media_api()
    source = build_media(tmp_path / "source.mov", vfr=vfr, offset=offset)
    media = api.prepare_media(source, tmp_path / "work", ClipPolicy(), deadline())
    assert media.source.normalized_path is None
    assert media.source.duration_ms == 32000
    assert rational(media.timeline.common_origin) == (5 if offset else 0)
    video = media.timeline.streams[0]
    times = [
        rational(p.normalized_pts) * rational(video.normalized_time_base) for p in video.points
    ]
    assert times[0] == 0
    assert Fraction(16) in times
    assert times[-1] == (Fraction(159, 5) if vfr else Fraction(319, 10))
    if vfr:
        assert Fraction(1, 10) in {b - a for a, b in itertools.pairwise(times)}
        assert Fraction(1, 5) in {b - a for a, b in itertools.pairwise(times)}
    assert media.audio.offset_ms == 0
    with wave.open(str(media.audio.path), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels()) == (16000, 1)
        samples = array("h", wav.readframes(wav.getnframes()))
    first_active = next(i for i, sample in enumerate(samples) if abs(sample) > 100)
    assert abs(first_active / 16000 - (4 if offset else 2)) < 0.001
    assert len(samples) == 512000
    proxy = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "frame=pts_time",
                "-of",
                "json",
                str(media.proxy.path),
            ]
        )
    )
    assert [Fraction(f["pts_time"]) for f in proxy["frames"]] == times
    manifest = json.loads((tmp_path / "work" / "media-manifest.json").read_text())
    assert manifest["versions"]["ffmpeg"].startswith("ffmpeg version")
    assert manifest["source_sha256"] == media.source.sha256


def test_no_audio_is_explicit_and_has_no_synthetic_track(tmp_path):
    api = media_api()
    media = api.prepare_media(
        build_media(tmp_path / "silent.mov", audio=False),
        tmp_path / "work",
        ClipPolicy(),
        deadline(),
    )
    assert media.audio is None
    streams = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(media.proxy.path)]
        )
    )
    assert [s["codec_type"] for s in streams["streams"]] == ["video"]


def test_invalid_input_is_rejected(tmp_path):
    api = media_api()
    short = build_media(tmp_path / "short.mov", duration=2)
    with pytest.raises(api.MediaError) as error:
        api.prepare_media(short, tmp_path / "short-work", ClipPolicy(), deadline())
    assert error.value.code == "input_invalid"
    corrupt = tmp_path / "broken.mp4"
    corrupt.write_bytes(b"this is not media")
    with pytest.raises(api.MediaError) as error:
        api.prepare_media(corrupt, tmp_path / "bad-work", ClipPolicy(), deadline())
    assert error.value.code == "media_failed"
    large = tmp_path / "large.mp4"
    with large.open("wb") as stream:
        stream.truncate(500_000_001)
    with pytest.raises(api.MediaError) as error:
        api.prepare_media(large, tmp_path / "large-work", ClipPolicy(), deadline())
    assert error.value.code == "input_invalid"


def test_expired_deadline_starts_no_processing(tmp_path):
    api = media_api()
    with pytest.raises(api.MediaError) as error:
        api.prepare_media(
            tmp_path / "missing.mov",
            tmp_path / "work",
            ClipPolicy(),
            datetime.now(UTC) - timedelta(seconds=1),
        )
    assert error.value.code == "job_deadline_exceeded"
    assert not (tmp_path / "work").exists()


def boundary_api():
    assert importlib.util.find_spec("auto_clip.media.boundaries"), "boundaries not implemented"
    return importlib.import_module("auto_clip.media.boundaries")


def test_real_shot_cuts_use_decoded_vfr_pts(tmp_path):
    boundaries = boundary_api()
    media = media_api().prepare_media(
        build_media(tmp_path / "cuts.mov", vfr=True, offset=True, audio=False),
        tmp_path / "work",
        ClipPolicy(),
        deadline(),
    )
    evidence = boundaries.detect_boundaries(media, deadline())
    assert [shot.start_ms for shot in evidence.shots] == [0, 16000]
    assert evidence.shots[-1].end_ms == 31900
    assert rational(evidence.shots[1].pts.start_pts) == 215040
    assert not evidence.speech_regions


def test_real_cpu_silero_detects_local_synthesized_speech(tmp_path):
    boundaries = boundary_api()
    media = media_api().prepare_media(
        build_speech_media(tmp_path / "speech.mov"), tmp_path / "work", ClipPolicy(), deadline()
    )
    evidence = boundaries.detect_boundaries(
        media, deadline(), model_path=Path(".cache/models/silero_vad.onnx")
    )
    assert evidence.speech_regions, "Actual Silero CPU inference must detect the synthetic speech"
    assert all(3900 < r.start_ms < r.end_ms < 20000 for r in evidence.speech_regions)
    assert sum(r.end_ms - r.start_ms for r in evidence.speech_regions) > 3000
    manifest = json.loads((tmp_path / "work" / "boundaries-manifest.json").read_text())
    assert manifest["vad"]["provider"] == "CPUExecutionProvider"
    assert manifest["vad"]["model_sha256"] == (
        "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
    )
    assert manifest["versions"]["scenedetect"]


def test_missing_vad_model_is_clear_failure_not_empty_speech(tmp_path):
    boundaries = boundary_api()
    api = media_api()
    media = api.prepare_media(
        build_media(tmp_path / "audio.mov"), tmp_path / "work", ClipPolicy(), deadline()
    )
    with pytest.raises(api.MediaError, match="model") as error:
        boundaries.detect_boundaries(media, deadline(), model_path=tmp_path / "missing.onnx")
    assert error.value.code == "configuration_invalid"


def test_corrupt_pts_fails_closed_without_invented_mapping(tmp_path):
    api = media_api()
    source = build_media(tmp_path / "bad-pts.mov")
    corrupt_video_timestamps(source)
    with pytest.raises(api.MediaError) as error:
        api.prepare_media(source, tmp_path / "work", ClipPolicy(), deadline())
    assert error.value.code == "media_failed"
    assert not (tmp_path / "work" / "media-manifest.json").exists()


def test_audio_before_video_keeps_later_video_start_and_shots(tmp_path):
    api = media_api()
    media = api.prepare_media(
        build_media(tmp_path / "late-video.mov", video_delay=2),
        tmp_path / "work",
        ClipPolicy(),
        deadline(),
    )
    assert media.source.duration_ms == 34000
    assert rational(media.timeline.common_origin) == 0
    assert media.audio.offset_ms == 0
    evidence = boundary_api().detect_boundaries(media, deadline())
    assert [s.start_ms for s in evidence.shots] == [2000, 18000]
    assert evidence.shots[-1].end_ms == 34000


def test_subprocess_deadline_kills_work_and_reaps_child(tmp_path):
    from auto_clip.media.timeline import MediaError, run_tool

    marker = tmp_path / "should-never-exist"
    child = tmp_path / "slow_child.py"
    child.write_text(
        "import time, pathlib, sys\ntime.sleep(1)\n"
        "pathlib.Path(sys.argv[1]).write_text('orphan survived')\n"
    )
    start = time.monotonic()
    with pytest.raises(MediaError) as error:
        run_tool(
            [sys.executable, str(child), str(marker)], datetime.now(UTC) + timedelta(seconds=0.3)
        )
    assert error.value.code == "job_deadline_exceeded"
    assert time.monotonic() - start < 2
    time.sleep(1.1)
    assert not marker.exists()


def test_proxy_tracks_exact_video_end_for_vfr(tmp_path):
    api = media_api()
    media = api.prepare_media(
        build_media(tmp_path / "vfr.mov", vfr=True), tmp_path / "work", ClipPolicy(), deadline()
    )
    evidence = boundary_api().detect_boundaries(media, deadline())
    assert evidence.shots[-1].end_ms == 31900


@pytest.mark.parametrize("duration", [29, 300.1])
def test_duration_limits_reject_out_of_range_decoded_presentation(tmp_path, duration):
    api = media_api()
    with pytest.raises(api.MediaError) as error:
        api.prepare_media(
            build_media(tmp_path / "outside.mov", duration=duration, audio=False),
            tmp_path / "work",
            ClipPolicy(),
            deadline(),
        )
    assert error.value.code == "input_invalid"


@pytest.mark.parametrize("duration", [30, 181, 300])
def test_duration_limits_accept_in_range_decoded_presentation(tmp_path, duration):
    from auto_clip.models import BundleClipPolicy

    api = media_api()
    source = build_media(tmp_path / "inside.mov", duration=duration, audio=False)
    media = api.prepare_media(source, tmp_path / "work", BundleClipPolicy(), deadline())
    assert media.source.duration_ms == duration * 1000


def test_proxy_preserves_variable_last_frame_presentation_duration(tmp_path):
    source = build_media(tmp_path / "long-last-frame.mov")
    extend_last_video_frame(source)
    media = media_api().prepare_media(source, tmp_path / "work", ClipPolicy(), deadline())
    assert media.source.duration_ms == 32200
    evidence = boundary_api().detect_boundaries(media, deadline())
    assert evidence.shots[-1].end_ms == 32200


def test_fractional_audio_origin_does_not_round_on_source_video_clock(tmp_path):
    source = build_media(tmp_path / "fractional-origin.mov", video_delay=2, audio_delay=0.007)
    media = media_api().prepare_media(source, tmp_path / "work", ClipPolicy(), deadline())
    assert rational(media.timeline.common_origin) == Fraction(7, 1000)
    evidence = boundary_api().detect_boundaries(media, deadline())
    assert [s.start_ms for s in evidence.shots] == [1993, 17993]


def test_shot_representatives_are_real_images_at_actual_vfr_pts(tmp_path):
    import cv2
    import numpy as np

    media = media_api().prepare_media(
        build_media(tmp_path / "representatives.mov", vfr=True, offset=True, audio=False),
        tmp_path / "work",
        ClipPolicy(),
        deadline(),
    )
    evidence = boundary_api().detect_boundaries(media, deadline())
    assert len(evidence.keyframes) == len(evidence.shots) == 2
    assert [frame.time_ms for frame in evidence.keyframes] == [8000, 24000]
    assert [rational(frame.pts) for frame in evidence.keyframes] == [133120, 296960]
    for index, (shot, frame) in enumerate(zip(evidence.shots, evidence.keyframes)):
        assert shot.representative_frame_id == frame.frame_id
        assert shot.start_ms <= frame.time_ms < shot.end_ms
        assert frame.media.kind == "image"
        assert frame.media.mime_type == "image/jpeg"
        content = frame.media.path.read_bytes()
        assert hashlib.sha256(content).hexdigest() == frame.media.sha256
        decoded = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape == (90, 160, 3)
        pixel = decoded[45, 80]
        assert pixel[2 if index == 0 else 0] > 200
        assert pixel[0 if index == 0 else 2] < 20
    manifest = json.loads((tmp_path / "work" / "boundaries-manifest.json").read_text())
    assert manifest["evidence"] == evidence.model_dump(mode="json")
    assert not list((tmp_path / "work").glob(".boundaries-*"))


def test_boundary_failure_publishes_no_partial_keyframes(tmp_path):
    api = media_api()
    media = api.prepare_media(
        build_media(tmp_path / "failure.mov"), tmp_path / "work", ClipPolicy(), deadline()
    )
    broken_model = tmp_path / "broken.onnx"
    broken_model.write_bytes(b"not a valid ONNX model")
    with pytest.raises(api.MediaError):
        boundary_api().detect_boundaries(media, deadline(), model_path=broken_model)
    assert not (tmp_path / "work" / "boundaries-manifest.json").exists()
    assert not list((tmp_path / "work").rglob("*.jpg"))
    assert not list((tmp_path / "work").glob(".boundaries-*"))


def test_internal_audio_gap_preserves_markers_in_wav_and_proxy(tmp_path):
    source = build_audio_discontinuity(tmp_path / "positive-gap.mov", shift_seconds=0.05)
    media = media_api().prepare_media(source, tmp_path / "work", ClipPolicy(), deadline())
    with wave.open(str(media.audio.path), "rb") as wav:
        wav_samples = array("h", wav.readframes(wav.getnframes()))
    proxy_samples = array(
        "h",
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(media.proxy.path),
                "-map",
                "0:a:0",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "s16le",
                "pipe:1",
            ],
            timeout=30,
        ),
    )
    for samples in (wav_samples, proxy_samples):
        first = next(i for i in range(3 * 16000, 5 * 16000) if abs(samples[i]) > 6000)
        second = next(i for i in range(19 * 16000, 21 * 16000) if abs(samples[i]) > 6000)
        assert abs(first / 16000 - 4.0) < 0.005
        assert abs(second / 16000 - 20.05) < 0.005
        if samples is wav_samples:
            assert abs(second - first - 256800) <= 1
    manifest = json.loads((tmp_path / "work" / "media-manifest.json").read_text())
    assert len(manifest["audio_gaps"]) == 1
    gap = manifest["audio_gaps"][0]
    gap_start = Fraction(**gap["start_common_seconds"])
    gap_end = Fraction(**gap["end_common_seconds"])
    assert gap_end - gap_start == Fraction(1, 20)


def test_internal_audio_overlap_fails_without_dropping_samples(tmp_path):
    api = media_api()
    source = build_audio_discontinuity(tmp_path / "negative-gap.mov", shift_seconds=-0.05)
    with pytest.raises(api.MediaError, match="overlap") as error:
        api.prepare_media(source, tmp_path / "work", ClipPolicy(), deadline())
    assert error.value.code == "media_failed"
    assert not (tmp_path / "work" / "media-manifest.json").exists()


def test_one_sample_aac_overlap_prepares_audio_and_preserves_timing(tmp_path):
    api = media_api()
    source = build_audio_discontinuity(tmp_path / "one-sample.mov", shift_seconds=-1 / 16000)
    work = tmp_path / "work"
    media = api.prepare_media(source, work, ClipPolicy(), deadline())
    with wave.open(str(media.audio.path), "rb") as wav:
        assert wav.getnframes() == 512000
        samples = array("h", wav.readframes(wav.getnframes()))
    first = next(i for i in range(3 * 16000, 5 * 16000) if abs(samples[i]) > 6000)
    second = next(i for i in range(19 * 16000, 21 * 16000) if abs(samples[i]) > 6000)
    assert abs(second - first - (16 * 16000 - 1)) <= 1
    assert media.proxy.path.is_file()
    assert json.loads((work / "media-manifest.json").read_text())["audio_gaps"] == []


def test_anamorphic_keyframes_are_square_pixels_with_preserved_display_shape(tmp_path):
    import cv2
    import numpy as np

    media = media_api().prepare_media(
        build_media(tmp_path / "anamorphic.mov", audio=False, sar="4/3"),
        tmp_path / "work",
        ClipPolicy(),
        deadline(),
    )
    evidence = boundary_api().detect_boundaries(media, deadline())
    for keyframe in evidence.keyframes:
        decoded = cv2.imdecode(
            np.frombuffer(keyframe.media.path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        # 160 coded pixels * 4/3 SAR = 213.333 display pixels, rounded once for JPEG.
        assert decoded.shape == (90, 213, 3)
    assert [frame.time_ms for frame in evidence.keyframes] == [8000, 24000]
