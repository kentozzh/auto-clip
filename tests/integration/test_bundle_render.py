"""Render two real source files and check decoded long-form output."""

import hashlib
import subprocess
import wave
from datetime import UTC, datetime, timedelta
from fractions import Fraction

import av
import numpy as np
import pytest

from auto_clip.media.prepare import prepare_media
from auto_clip.media.timeline import MediaError, fraction, rational
from auto_clip.models import (
    BundleClipPolicy,
    BundleRenderMap,
    BundleRenderSegment,
    BundleSourceSegment,
    BundleValidatedPlan,
    MediaRef,
)
from tests.fixtures.build_media import build_audio_discontinuity, build_media


def test_two_episode_render_preserves_audio_and_aspect_without_extending_duration(tmp_path):
    from auto_clip.media.render import render_bundle_clip
    from auto_clip.media.technical_review import check_bundle_technical

    deadline = datetime.now(UTC) + timedelta(minutes=8)
    policy = BundleClipPolicy()
    first = prepare_media(
        build_media(tmp_path / "ep2.mov", duration=65), tmp_path / "work2", policy, deadline
    )
    second = prepare_media(
        build_media(tmp_path / "ep3.mov", duration=65, vfr=True, offset=True, sar="2/1"),
        tmp_path / "work3",
        policy,
        deadline,
    )
    media_by_episode = {"ep-2": first, "ep-3": second}
    segments = []
    mapped = []
    for n, (episode_id, media) in enumerate(media_by_episode.items()):
        source_hash = media.source.sha256
        timeline = media.timeline.streams[0]
        base = fraction(timeline.original_time_base)
        origin = fraction(media.timeline.common_origin)
        start_pts = fraction(timeline.points[0].original_pts)
        end_pts = (origin + Fraction(65)) / base
        segments.append(
            BundleSourceSegment(
                episode_id=episode_id,
                source_hash=source_hash,
                start_ms=0,
                end_ms=65_000,
                evidence_ids=("event-1",),
            )
        )
        mapped.append(
            BundleRenderSegment(
                episode_id=episode_id,
                episode_index=n + 2,
                source_hash=source_hash,
                source_start_ms=0,
                source_end_ms=65_000,
                source_start_pts=rational(start_pts),
                source_end_pts=rational(end_pts),
                source_time_base=rational(base),
                output_start_ms=n * 65_000,
                output_end_ms=(n + 1) * 65_000,
            )
        )
    plan = BundleValidatedPlan(
        candidate_id="cut-1",
        bundle_hash="f" * 64,
        segments=tuple(segments),
        render_map=BundleRenderMap(segments=tuple(mapped)),
    )
    clip = render_bundle_clip(media_by_episode, plan, policy, tmp_path / "output", deadline)
    assert clip.media.path.is_file()
    assert hashlib.sha256(clip.media.path.read_bytes()).hexdigest() == clip.media.sha256
    report = check_bundle_technical(clip, plan, media_by_episode, policy, deadline)
    assert report.verdict == "pass", report.defects
    assert 129_900 <= report.video_presentation.end_ms <= 130_100
    assert report.audio_presentation is not None
    with av.open(str(clip.media.path)) as output:
        assert output.streams.video[0].width == 160
        assert output.streams.video[0].height == 90
        assert output.streams.audio
        output.seek(int(80 * av.time_base))
        frame = next(output.decode(video=0))
        pixels = frame.to_ndarray(format="rgb24")
        # Episode 3 has a wider display aspect, so its top border is black.
        assert pixels[2, 80].max() < 20
        assert pixels[45, 80, 0] > pixels[45, 80, 2]

    # A persisted plan with shifted native PTS must not silently render different content.
    shifted = plan.model_dump(mode="json")
    mapped_last = shifted["render_map"]["segments"][1]
    delta = Fraction(5) / fraction(second.timeline.streams[0].original_time_base)
    for key in ("source_start_pts", "source_end_pts"):
        mapped_last[key] = rational(
            fraction(getattr(plan.render_map.segments[1], key)) + delta
        ).model_dump()
    bad_plan = BundleValidatedPlan.model_validate(shifted)
    with pytest.raises(MediaError, match="PTS"):
        render_bundle_clip(media_by_episode, bad_plan, policy, tmp_path / "wrong-pts", deadline)

    unsafe_id = plan.model_copy(update={"candidate_id": "../victim"})
    safe_dir = tmp_path / "safe-output"
    safe_clip = render_bundle_clip(media_by_episode, unsafe_id, policy, safe_dir, deadline)
    assert safe_clip.media.path.resolve().parent == safe_dir.resolve()

    forged = tmp_path / "forged.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=160x90:r=30:d=130",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-t",
            "130",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(forged),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    forged_clip = clip.model_copy(
        update={
            "media": MediaRef(
                path=forged,
                sha256=hashlib.sha256(forged.read_bytes()).hexdigest(),
                mime_type="video/mp4",
                kind="video",
            )
        }
    )
    forged_report = check_bundle_technical(forged_clip, plan, media_by_episode, policy, deadline)
    assert forged_report.verdict == "fail"
    assert {check.name for check in forged_report.checks if check.verdict == "fail"} & {
        "source_video_content",
        "source_audio_content",
    }
    for name, video_input, audio_input, failed_check in (
        ("wrong-video", forged, clip.media.path, "source_video_content"),
        ("wrong-audio", clip.media.path, forged, "source_audio_content"),
    ):
        mixed = tmp_path / f"{name}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-i",
                str(video_input),
                "-i",
                str(audio_input),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c",
                "copy",
                str(mixed),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        mixed_clip = clip.model_copy(
            update={
                "media": MediaRef(
                    path=mixed,
                    sha256=hashlib.sha256(mixed.read_bytes()).hexdigest(),
                    mime_type="video/mp4",
                    kind="video",
                )
            }
        )
        mixed_report = check_bundle_technical(mixed_clip, plan, media_by_episode, policy, deadline)
        failures = {check.name for check in mixed_report.checks if check.verdict == "fail"}
        assert failed_check in failures


@pytest.mark.parametrize("audio_after_fractional_frame_seam", [False, True])
def test_render_preserves_internal_audio_timestamp_gap(tmp_path, audio_after_fractional_frame_seam):
    from auto_clip.media.render import render_bundle_clip
    from auto_clip.media.technical_review import check_bundle_technical

    deadline = datetime.now(UTC) + timedelta(minutes=6)
    policy = BundleClipPolicy()
    sources = (
        prepare_media(
            build_audio_discontinuity(tmp_path / "gap.mp4", shift_seconds=0.05),
            tmp_path / "work-gap",
            policy,
            deadline,
        ),
        prepare_media(
            build_media(tmp_path / "silent.mov", duration=91, audio=False, fps=25),
            tmp_path / "work-silent",
            policy,
            deadline,
        ),
    )
    segments = []
    mapped = []
    cursor = 0
    lengths = (32_000, 90_000)
    audio_offset_ms = 0
    if audio_after_fractional_frame_seam:
        sources = sources[::-1]
        audio_offset_ms = 90_120
        lengths = (audio_offset_ms, 32_000)
    for index, (media, length) in enumerate(zip(sources, lengths, strict=True)):
        episode_id = f"ep-{index + 2}"
        video = media.timeline.streams[0]
        base = fraction(video.original_time_base)
        origin = fraction(media.timeline.common_origin)
        segments.append(
            BundleSourceSegment(
                episode_id=episode_id,
                source_hash=media.source.sha256,
                start_ms=0,
                end_ms=length,
                evidence_ids=("event-1",),
            )
        )
        mapped.append(
            BundleRenderSegment(
                episode_id=episode_id,
                episode_index=index + 2,
                source_hash=media.source.sha256,
                source_start_ms=0,
                source_end_ms=length,
                source_start_pts=rational(fraction(video.points[0].original_pts)),
                source_end_pts=rational((origin + Fraction(length, 1000)) / base),
                source_time_base=rational(base),
                output_start_ms=cursor,
                output_end_ms=cursor + length,
            )
        )
        cursor += length
    plan = BundleValidatedPlan(
        candidate_id="gap",
        bundle_hash="f" * 64,
        segments=tuple(segments),
        render_map=BundleRenderMap(segments=tuple(mapped)),
    )
    clip = render_bundle_clip(
        {"ep-2": sources[0], "ep-3": sources[1]}, plan, policy, tmp_path / "out", deadline
    )
    report = check_bundle_technical(
        clip, plan, {"ep-2": sources[0], "ep-3": sources[1]}, policy, deadline
    )
    assert report.verdict == "pass", report.defects
    wav = tmp_path / "rendered.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-i",
            str(clip.media.path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(wav),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    with wave.open(str(wav)) as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    audio_offset = audio_offset_ms * 16
    samples = samples[audio_offset:]
    window_start = 19 * 16_000 + 15_000
    marker = np.flatnonzero(np.abs(samples[window_start : 21 * 16_000]) > 3_000)
    assert marker.size
    onset = (window_start + int(marker[0])) / 16_000
    assert 20.04 <= onset <= 20.07
    reference_audio = sources[1 if audio_offset_ms else 0].audio
    with wave.open(str(reference_audio.path)) as stream:
        source_samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    expected = np.flatnonzero(np.abs(source_samples[window_start : 21 * 16_000]) > 3_000)[0]
    assert abs(int(marker[0]) - expected) <= 48
