"""Check decoded output presentation, source mapping, and complete decode."""

from __future__ import annotations

from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from auto_clip.media.timeline import (
    MediaError,
    MediaToolError,
    ceil_ms,
    decoded_clock,
    floor_ms,
    remaining,
    run_tool,
    sha256,
)

if TYPE_CHECKING:
    from auto_clip.editing.output_first import EditPlan
from auto_clip.models import (
    BundleClipPolicy,
    BundleRenderedClip,
    BundleValidatedPlan,
    MsInterval,
    PreparedMedia,
    Problem,
    TechnicalCheck,
    TechnicalReport,
)


def _presentation(stream: dict[str, str], frames: list[dict[str, int]]) -> MsInterval:
    base = Fraction(stream["time_base"])
    if base <= 0:
        raise ValueError("Invalid decoded time base")
    if stream["codec_type"] == "audio":
        samples_per_tick = base * int(stream["sample_rate"])
        for frame in frames:
            samples = frame["duration"] * samples_per_tick
            if samples <= 0 or samples.denominator != 1:
                raise ValueError("Invalid decoded audio sample count")
            frame["nb_samples"] = samples.numerator
    points, ends = decoded_clock(stream, frames)
    first = points[0] * base
    return MsInterval(start_ms=max(0, floor_ms(first)), end_ms=ceil_ms(max(ends)))


def _decode_presentations(
    path: Path, deadline_at: datetime, ffmpeg: str
) -> tuple[MsInterval | None, MsInterval | None]:
    # Keep FFmpeg's strict decoder error handling and report timestamps from the
    # same decoded frames. The video wrapper avoids copying raw pixel planes.
    args = [
        ffmpeg, "-hide_banner", "-v", "error", "-xerror", "-nostdin",
        "-err_detect", "explode", "-copyts", "-i", str(path),
        "-map", "0:v", "-map", "0:a?",
        "-fps_mode", "passthrough", "-enc_time_base:v",
    ]
    output_args = [
        "-c:v", "wrapped_avframe", "-c:a", "pcm_s16le",
        "-avoid_negative_ts", "disabled", "-f", "framecrc", "-",
    ]
    try:
        decoded = run_tool(args + ["demux"] + output_args, deadline_at)
    except MediaToolError as exc:
        if "invalid time base: demux" not in str(exc).casefold():
            raise
        # FFmpeg 6.0 rejects the newer option value before decoding starts.
        decoded = run_tool(args + ["-1"] + output_args, deadline_at)
    header_fields = {"#tb": "time_base", "#media_type": "codec_type", "#sample_rate": "sample_rate"}
    streams: dict[int, dict[str, str]] = {}
    frames: dict[int, list[dict[str, int]]] = {}
    presentations: dict[str, MsInterval | None] = {}
    try:
        for line in decoded.splitlines():
            if not line.strip():
                continue
            if line.startswith("#"):
                key, _, value = line.partition(":")
                field, _, index = key.partition(" ")
                if field in header_fields:
                    streams.setdefault(int(index), {})[header_fields[field]] = value.strip()
                continue
            index, _, pts, duration, _ = line.split(",", 4)
            timestamp = int(pts)
            if timestamp == -(1 << 63):
                raise ValueError("Decoded frame has no PTS")
            frames.setdefault(int(index), []).append({"pts": timestamp, "duration": int(duration)})

        if frames.keys() - streams.keys():
            raise ValueError("Decoded frame has no stream metadata")
        for index, stream in sorted(streams.items()):
            kind = stream["codec_type"]
            track = frames.get(index)
            presentation = _presentation(stream, track) if track else None
            presentations.setdefault(kind, presentation)
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise MediaError("media_failed", "Invalid decoded frame timing from FFmpeg") from exc
    return presentations.get("video"), presentations.get("audio")


def video_map_tolerance_ms(plan):
    """Allow for per-segment frame rounding in the output-first renderer."""
    return max(100, 34 * len(plan.render_map.segments))


def check_bundle_technical(
    clip: BundleRenderedClip,
    plan: BundleValidatedPlan | EditPlan,
    media_by_episode: dict[str, PreparedMedia],
    policy: BundleClipPolicy,
    deadline_at: datetime,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",  # Retained for callers of the previous two-tool check.
    output_first: bool = False,
) -> TechnicalReport:
    """Use decoded frames and samples; container duration alone cannot qualify a clip."""
    if not output_first:
        from auto_clip.media.source_check import compare_audio_content, compare_video_content

    remaining(deadline_at)
    if clip.bundle_hash != plan.bundle_hash or clip.render_map != plan.render_map:
        raise MediaError("candidate_invalid", "Technical check received a different render map")
    verified: set[str] = set()
    for segment in plan.render_map.segments:
        source = media_by_episode.get(segment.episode_id)
        if source is None or source.source.sha256 != segment.source_hash:
            raise MediaError("candidate_invalid", "Technical check source map is incomplete")
        if output_first and segment.episode_id not in verified:
            try:
                intact = sha256(source.source.path, deadline_at) == segment.source_hash
            except OSError:
                intact = False
            if not intact:
                raise MediaError("source_identity_changed", "Source changed before delivery")
            verified.add(segment.episode_id)
    if sha256(clip.media.path, deadline_at) != clip.media.sha256:
        raise MediaError("media_failed", "Rendered clip hash differs from artifact")
    video, audio = _decode_presentations(clip.media.path, deadline_at, ffmpeg)
    if video is None:
        raise MediaError("media_failed", "Rendered clip has no decoded video presentation")
    defects: list[Problem] = []
    checks: list[TechnicalCheck] = []

    def check(name: str, good: bool, detail: str) -> None:
        checks.append(TechnicalCheck(name=name, verdict="pass" if good else "fail", detail=detail))
        if not good:
            defects.append(
                Problem(
                    code="candidate_invalid",
                    stage="technical_review",
                    message=detail,
                    category="technical",
                )
            )

    video_length = video.end_ms - video.start_ms
    planned = plan.render_map.segments[-1].output_end_ms
    minimum_ms = 1 if output_first else policy.min_duration_ms
    maximum_ms = policy.hard_max_duration_ms
    mapping_tolerance = video_map_tolerance_ms(plan) if output_first else 100
    check(
        "video_duration",
        minimum_ms <= (video.end_ms if output_first else video_length) <= maximum_ms,
        f"Decoded video presentation is {video_length} ms",
    )
    check(
        "video_map",
        abs(video_length - planned) <= mapping_tolerance and video.start_ms <= 100,
        f"Decoded video presentation differs from {planned} ms plan",
    )
    check("audio_present", audio is not None, "Rendered audio stream is missing")
    if audio is not None:
        audio_length = audio.end_ms - audio.start_ms
        check(
            "audio_duration",
            minimum_ms <= (audio.end_ms if output_first else audio_length) <= maximum_ms,
            f"Decoded audio presentation is {audio_length} ms",
        )
        check(
            "audio_map",
            abs(audio_length - planned) <= 100 and audio.start_ms <= 100,
            f"Decoded audio presentation differs from {planned} ms plan",
        )
        if output_first:
            check("av_sync", abs(audio.end_ms - video.end_ms) <= mapping_tolerance,
                  "Decoded audio and video end at different times")
        else:
            audio_ok, audio_error, seams_ok = compare_audio_content(
                clip.media.path, plan, media_by_episode, deadline_at
            )
            check(
                "source_audio_content",
                audio_ok,
                f"Per-segment source/output audio envelope error is {audio_error:.3f}",
            )
            check("audio_seams", seams_ok, "Obvious output audio level jump at a segment seam")
    if not output_first:
        video_ok, video_error = compare_video_content(
            clip.media.path, plan, media_by_episode, policy, deadline_at
        )
        check(
            "source_video_content",
            video_ok,
            f"Per-segment source/output frame difference is {video_error:.1f}",
        )
    return TechnicalReport(
        verdict="fail" if defects else "pass",
        checks=tuple(checks),
        video_presentation=video,
        audio_presentation=audio,
        defects=tuple(defects),
    )
