"""Bounded complete-file data URIs, including video audio, without public storage."""

import asyncio
import base64
import json
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from auto_clip.config import BailianOptions
from auto_clip.media.timeline import MediaError, media_cancel_scope, run_tool, sha256
from auto_clip.models import MediaRef
from auto_clip.providers.base import ProviderError


def inline_media_raw_limit(max_inline_bytes: int) -> int:
    """Allow for Base64 expansion and the data URI prefix."""
    return (max_inline_bytes // 4) * 3 - 1024


def _probe(path: Path, deadline_at: datetime) -> dict:
    return json.loads(
        run_tool(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            deadline_at,
        )
    )


def _encode(media: MediaRef, options: BailianOptions, deadline_at: datetime) -> str:
    try:
        if sha256(media.path, deadline_at) != media.sha256:
            raise ProviderError(
                "Media is unavailable or its checksum has changed",
                code="input_invalid",
                stage="episode_understanding",
            )
        raw_limit = inline_media_raw_limit(options.max_inline_bytes)
        if media.path.stat().st_size <= raw_limit:
            return f"data:{media.mime_type};base64," + base64.b64encode(
                media.path.read_bytes()
            ).decode("ascii")
        if media.kind != "video":
            raise ProviderError(
                "Media exceeds the inline size limit",
                code="input_invalid",
                stage="episode_understanding",
            )
        original = _probe(media.path, deadline_at)
        video = next(stream for stream in original["streams"] if stream["codec_type"] == "video")
        time_base = Fraction(video["time_base"])
        duration = float(original["format"]["duration"])
        audio = any(stream["codec_type"] == "audio" for stream in original["streams"])
        # Reserve muxing overhead and retain an intelligible audio bitrate.
        bitrate = int(raw_limit * 8 / duration * 0.85) - (48000 if audio else 0)
        if bitrate < 32000:
            raise ProviderError(
                "Inline video budget is too small for full-duration media",
                code="configuration_invalid",
                stage="episode_understanding",
            )
        with TemporaryDirectory(prefix="auto-clip-qwen-") as temporary:
            output = Path(temporary) / "transport.mp4"
            edge = str(options.video_max_long_edge)
            run_tool(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-v",
                    "error",
                    "-nostdin",
                    "-y",
                    "-copyts",
                    "-i",
                    str(media.path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-vf",
                    f"scale={edge}:{edge}:force_original_aspect_ratio=decrease:force_divisible_by=2",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-bf",
                    "0",
                    "-fps_mode",
                    "passthrough",
                    "-enc_time_base:v",
                    str(time_base),
                    "-video_track_timescale",
                    str(time_base.denominator),
                    "-b:v",
                    str(bitrate),
                    "-maxrate",
                    str(bitrate),
                    "-bufsize",
                    str(bitrate * 2),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "48000",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-avoid_negative_ts",
                    "disabled",
                    "-movflags",
                    "+faststart",
                    str(output),
                ],
                deadline_at,
            )
            checked = _probe(output, deadline_at)
            if (
                abs(float(checked["format"]["duration"]) - duration) > 0.15
                or audio != any(s["codec_type"] == "audio" for s in checked["streams"])
                or output.stat().st_size > raw_limit
            ):
                raise ProviderError(
                    "Cannot fit complete audio-video into the inline limit",
                    code="input_invalid",
                    stage="episode_understanding",
                )
            encoded = base64.b64encode(output.read_bytes()).decode("ascii")
            return "data:video/mp4;base64," + encoded
    except ProviderError:
        raise
    except (OSError, ValueError, KeyError, TypeError, MediaError):
        code = "job_deadline_exceeded" if datetime.now(UTC) >= deadline_at else "input_invalid"
        # No raw FFmpeg paths/stderr or media payloads escape into job errors.
        raise ProviderError(
            "Cannot prepare complete media for Bailian", code=code, stage="episode_understanding"
        ) from None


async def media_data_uri(media: MediaRef, options: BailianOptions, deadline_at: datetime) -> str:
    import threading

    cancel = threading.Event()
    try:
        with media_cancel_scope(cancel):
            return await asyncio.to_thread(_encode, media, options, deadline_at)
    finally:
        cancel.set()
