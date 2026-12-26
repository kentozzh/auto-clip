"""Precise multi-source FFmpeg rendering from original files."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from decimal import Decimal, localcontext
from fractions import Fraction
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from auto_clip.media.artifacts import artifact_stem
from auto_clip.media.timeline import (
    MediaError,
    MediaToolError,
    fraction,
    remaining,
    run_tool,
    sha256,
)
from auto_clip.models import (
    BundleClipPolicy,
    BundleRenderedClip,
    BundleValidatedPlan,
    MediaRef,
    PreparedMedia,
)

if TYPE_CHECKING:
    from auto_clip.editing.output_first import EditPlan


_SEEK_PREROLL_SECONDS = 2
_LOG = logging.getLogger(__name__)
_ENCODER_ARGS = {
    "libx264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"],
    "h264_nvenc": [
        "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq",
        "-rc", "vbr", "-cq", "20", "-b:v", "0",
    ],
}


def _seconds(value: Fraction) -> str:
    with localcontext() as context:
        context.prec = 28
        return format(Decimal(value.numerator) / Decimal(value.denominator), ".12f")


def _render_input_args(media: PreparedMedia, cut_start: Fraction) -> list[str]:
    source = ["-i", str(media.source.path)]
    # Keep decoder preroll, and round the absolute demux seek down to a microsecond.
    seek_us = floor((cut_start - _SEEK_PREROLL_SECONDS) * 1_000_000)
    if seek_us <= 0:
        return source
    seek = Fraction(seek_us, 1_000_000)
    for stream in media.timeline.streams:
        base = fraction(stream.original_time_base)
        first = fraction(stream.points[0].original_pts) * base
        last = fraction(stream.points[-1].original_pts) * base
        # An offset or shorter track may have no usable packet around the seek.
        if not first < seek < last:
            return source
    return ["-seek_timestamp", "1", "-ss", f"{seek_us}us", "-noaccurate_seek", *source]


def _display_size(media: PreparedMedia) -> tuple[Fraction, Fraction]:
    video = next((item for item in media.source.streams if item.kind == "video"), None)
    if video is None or video.width is None or video.height is None:
        raise MediaError("media_failed", "Source has no video dimensions")
    sar = fraction(video.sample_aspect_ratio) if video.sample_aspect_ratio else Fraction(1)
    width, height = Fraction(video.width) * sar, Fraction(video.height)
    return (height, width) if video.rotation_degrees % 180 else (width, height)


def _even(value: Fraction) -> int:
    return max(2, int(value) // 2 * 2)


def _canvas(media: PreparedMedia, policy: BundleClipPolicy) -> tuple[int, int]:
    width, height = _display_size(media)
    scale = min(Fraction(1), Fraction(policy.max_long_edge, max(width, height)))
    return _even(width * scale), _even(height * scale)


def _fit(media: PreparedMedia, canvas: tuple[int, int]) -> tuple[int, int]:
    width, height = _display_size(media)
    scale = min(Fraction(1), Fraction(canvas[0], width), Fraction(canvas[1], height))
    return _even(width * scale), _even(height * scale)


def render_bundle_clip(
    media_by_episode: dict[str, PreparedMedia],
    plan: BundleValidatedPlan | EditPlan,
    policy: BundleClipPolicy,
    output_dir: Path,
    deadline_at: datetime,
    *,
    evidence=None,
    render_attempt: int = 1,
    ffmpeg: str = "ffmpeg",
    output_first: bool = False,
) -> BundleRenderedClip:
    """Decode, trim and encode once; publish only a complete staged artifact."""
    remaining(deadline_at)
    if render_attempt not in (1, 2):
        raise ValueError("render_attempt must be 1 or 2")
    minimum_ms = 1 if output_first else policy.min_duration_ms
    if not minimum_ms <= plan.render_map.segments[-1].output_end_ms <= policy.hard_max_duration_ms:
        raise MediaError("candidate_invalid", "Validated plan duration is outside delivery limits")
    verified: set[str] = set()
    for segment in plan.render_map.segments:
        media = media_by_episode.get(segment.episode_id)
        if media is None or media.source.sha256 != segment.source_hash:
            raise MediaError("candidate_invalid", "Render plan references another episode or hash")
        if segment.episode_id not in verified:
            if sha256(media.source.path, deadline_at) != segment.source_hash:
                raise MediaError("input_invalid", "Original source content changed before rendering")
            verified.add(segment.episode_id)
        if fraction(segment.source_time_base) != fraction(
            media.timeline.streams[0].original_time_base
        ):
            raise MediaError(
                "candidate_invalid", "Render PTS time base differs from original video"
            )
        origin = fraction(media.timeline.common_origin)
        for milliseconds, pts in (
            (segment.source_start_ms, segment.source_start_pts),
            (segment.source_end_ms, segment.source_end_pts),
        ):
            actual_ms = (fraction(pts) * fraction(segment.source_time_base) - origin) * 1000
            if abs(actual_ms - milliseconds) > 2:
                raise MediaError("candidate_invalid", "Render PTS differs from mapped source time")

    canvas = _canvas(media_by_episode[plan.render_map.segments[0].episode_id], policy)
    args = [ffmpeg, "-hide_banner", "-v", "error", "-nostdin", "-y", "-copyts"]
    filters: list[str] = []
    video_inputs: list[str] = []
    audio_inputs: list[str] = []
    for index, segment in enumerate(plan.render_map.segments):
        media = media_by_episode[segment.episode_id]
        source_base = fraction(segment.source_time_base)
        start_pts = fraction(segment.source_start_pts)
        end_pts = fraction(segment.source_end_pts)
        start, end = start_pts * source_base, end_pts * source_base
        args.extend(_render_input_args(media, start))
        length_ms = segment.output_end_ms - segment.output_start_ms
        length = Fraction(length_ms, 1000)
        audio_samples = length_ms * 48
        fitted = _fit(media, canvas)
        filters.append(
            f"[{index}:{media.source.streams[0].stream_index}]"
            f"settb=expr={source_base},"
            f"trim=start_pts={ceil(start_pts)}:end_pts={ceil(end_pts)},"
            "setpts=PTS-STARTPTS,"
            f"scale={fitted[0]}:{fitted[1]}:flags=lanczos,setsar=1,"
            f"pad={canvas[0]}:{canvas[1]}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"fps=30,trim=duration={_seconds(length)},setpts=PTS-STARTPTS[v{index}]"
        )
        audio = next((stream for stream in media.source.streams if stream.kind == "audio"), None)
        if audio is not None:
            filters.append(
                f"[{index}:{audio.stream_index}]atrim=start={_seconds(start)}:end={_seconds(end)},"
                f"asetpts=PTS-{_seconds(start)}/TB,"
                "aresample=48000:async=1:min_hard_comp=0:first_pts=0,"
                f"apad,atrim=end_sample={audio_samples},asetpts=PTS-STARTPTS[a{index}]"
            )
        else:
            filters.append(
                f"anullsrc=r=48000:cl=stereo,atrim=end_sample={audio_samples},"
                f"asetpts=PTS-STARTPTS[a{index}]"
            )
        video_inputs.append(f"[v{index}]")
        audio_inputs.append(f"[a{index}]")
    # A joint concat pads short audio to the rounded video frame duration at each seam.
    filters.append("".join(video_inputs) + f"concat=n={len(video_inputs)}:v=1:a=0[v]")
    filters.append("".join(audio_inputs) + f"concat=n={len(audio_inputs)}:v=0:a=1[a]")
    args += ["-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]"]
    encoder = policy.video_encoder
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".render-", dir=output_dir) as staging:
        staged = Path(staging) / "clip.mp4"
        output_args = [
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", str(staged),
        ]
        try:
            run_tool(args + _ENCODER_ARGS[encoder] + output_args, deadline_at)
        except MediaToolError:
            if encoder != "h264_nvenc":
                raise
            _LOG.warning("Retrying failed NVENC render with libx264")
            staged.unlink(missing_ok=True)
            encoder = "libx264"
            run_tool(args + _ENCODER_ARGS[encoder] + output_args, deadline_at)
        digest = sha256(staged, deadline_at)
        # Delivery can share this inode, so flush the completed encode before publishing it.
        with staged.open("r+b") as video:
            os.fsync(video.fileno())
        target = output_dir / f"{artifact_stem(plan.candidate_id)}-attempt-{render_attempt}.mp4"
        staged.replace(target)
    subtitle = None
    if evidence is not None:
        from auto_clip.media.subtitles import write_bundle_subtitles

        subtitle = write_bundle_subtitles(plan, evidence, output_dir, deadline_at)
    return BundleRenderedClip(
        candidate_id=plan.candidate_id,
        bundle_hash=plan.bundle_hash,
        media=MediaRef(path=target, sha256=digest, mime_type="video/mp4", kind="video"),
        render_map=plan.render_map,
        duration_ms=plan.render_map.segments[-1].output_end_ms,
        subtitle=subtitle,
        render_attempt=render_attempt,
        video_encoder=encoder,
    )
