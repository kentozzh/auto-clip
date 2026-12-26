"""Exact media timestamps. No timestamp is inferred from nominal FPS.

Missing/duplicate/regressing decoded timestamps are rejected. There is no safe
generic repair for those inputs: inventing a clock would lose source alignment.
Healthy VFR and nonzero starts require only an exact origin translation, not a
normalized intermediate file. Source PTS remain in source time-base ticks;
normalized PTS are rational ticks on that same base.
"""

import asyncio
import hashlib
import itertools
import json
import subprocess
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from auto_clip.models import PtsMapping, Rational, StreamTimeline, TimelineMap

_MEDIA_CANCEL = ContextVar("auto_clip_media_cancel", default=None)


@contextmanager
def media_cancel_scope(event: threading.Event):
    """Pass a worker cancellation signal into asyncio.to_thread media work."""
    token = _MEDIA_CANCEL.set(event)
    try:
        yield
    finally:
        _MEDIA_CANCEL.reset(token)


async def render_in_thread(render, *args, **kwargs):
    """Cancel native encoding and wait for its exit before releasing the database slot."""
    cancel = threading.Event()

    def encode():
        with media_cancel_scope(cancel):
            return render(*args, **kwargs)

    task = asyncio.create_task(asyncio.to_thread(encode))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        cancel.set()
        # A second cancellation (e.g. shutdown during pause) must also wait for FFmpeg.
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                continue
        if not task.cancelled():
            task.exception()
        raise


class MediaError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class MediaToolError(MediaError):
    """A media subprocess ran and reported a failure."""


def remaining(deadline_at: datetime) -> float:
    if deadline_at.tzinfo is None:
        raise ValueError("deadline_at must include a timezone")
    seconds = (deadline_at - datetime.now(UTC)).total_seconds()
    if seconds <= 0:
        raise MediaError("job_deadline_exceeded", "Media processing deadline exceeded")
    return seconds


def run_tool(argv: list[str], deadline_at: datetime, *, env: dict[str, str] | None = None) -> str:
    """Native argv only; timeout/cancellation always kills and reaps the child."""
    timeout = remaining(deadline_at)
    cancel = _MEDIA_CANCEL.get()
    if cancel is not None and cancel.is_set():
        raise MediaError("media_failed", "Media processing cancelled")
    try:
        process = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        raise MediaError("media_failed", f"Cannot start media tool: {Path(argv[0]).name}") from exc
    try:
        if cancel is None:
            stdout, stderr = process.communicate(timeout=timeout)
        else:
            while True:
                if cancel.is_set():
                    process.kill()
                    process.communicate()
                    raise MediaError("media_failed", "Media processing cancelled")
                try:
                    stdout, stderr = process.communicate(timeout=min(0.25, remaining(deadline_at)))
                    break
                except subprocess.TimeoutExpired:
                    continue
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.communicate()
        raise MediaError("job_deadline_exceeded", "Media tool exceeded task deadline") from exc
    except BaseException:
        process.kill()
        process.communicate()
        raise
    if process.returncode or stderr.strip():
        # Tools run at loglevel=error; even decoders which return 0 after a
        # damaged packet must not let partial media appear successfully prepared.
        raise MediaToolError(
            "media_failed",
            f"{Path(argv[0]).name} failed: " + stderr.decode("utf-8", errors="replace")[-2000:],
        )
    remaining(deadline_at)
    return stdout.decode("utf-8")


def sha256(path: Path, deadline_at: datetime) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            remaining(deadline_at)
            digest.update(block)
    return digest.hexdigest()


def rational(value: Fraction | int) -> Rational:
    value = Fraction(value)
    return Rational(numerator=value.numerator, denominator=value.denominator)


def fraction(value: Rational) -> Fraction:
    return Fraction(value.numerator, value.denominator)


def floor_ms(value: Fraction) -> int:
    return value.numerator * 1000 // value.denominator


def ceil_ms(value: Fraction) -> int:
    return -(-value.numerator * 1000 // value.denominator)


def probe(path: Path, deadline_at: datetime, ffprobe: str) -> dict:
    try:
        result = json.loads(
            run_tool(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-err_detect",
                    "explode",
                    "-show_format",
                    "-show_streams",
                    "-show_frames",
                    "-show_entries",
                    "frame=stream_index,pts,duration,nb_samples:stream:format",
                    "-of",
                    "json",
                    str(path),
                ],
                deadline_at,
            )
        )
    except (ValueError, KeyError) as exc:
        raise MediaError("media_failed", "Invalid media probe output") from exc
    return result


def decoded_clock(stream: dict, frames: list[dict]) -> tuple[list[int], list[Fraction]]:
    base = Fraction(stream["time_base"])
    if not frames:
        raise MediaError("media_failed", "Selected media stream has no decoded frames")
    try:
        pts = [int(frame["pts"]) for frame in frames]
        if any(a >= b for a, b in itertools.pairwise(pts)):
            raise ValueError("nonmonotonic timestamps")
        sample_period = (
            Fraction(1, int(stream["sample_rate"])) if stream["codec_type"] == "audio" else None
        )
        ends = []
        for index, frame in enumerate(frames):
            start = pts[index] * base
            if sample_period is not None:
                if ends and start < ends[-1]:
                    overlap = ends[-1] - start
                    if overlap > sample_period:
                        # Some AAC muxes timestamp a 1024-sample frame as 1022 samples.
                        # Accept that tiny discrepancy only at a confirmed presentation edge.
                        declared_ticks = frames[index - 1].get("duration")
                        if (overlap > 2 * sample_period or declared_ticks is None
                                or int(declared_ticks) != pts[index] - pts[index - 1]):
                            raise MediaError(
                                "media_failed", "Audio timestamps overlap; refusing to discard samples"
                            )
                    # Clip just the overlapping tail to the actual next PTS to avoid drift.
                    ends[-1] = start
                duration = int(frame["nb_samples"]) * sample_period
            elif int(frame.get("duration", 0)) > 0:
                duration = int(frame["duration"]) * base
            elif index + 1 < len(pts):
                duration = (pts[index + 1] - pts[index]) * base
            else:
                raise ValueError("last frame has no presentation duration")
            if duration <= 0:
                raise ValueError("invalid presentation duration")
            ends.append(start + duration)
        return pts, ends
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise MediaError(
            "media_failed", "Unrecoverable timestamps: refusing to invent source PTS"
        ) from exc


def make_timeline(clocks: list[tuple[dict, list[int], list[Fraction]]]) -> TimelineMap:
    origin = min(pts[0] * Fraction(stream["time_base"]) for stream, pts, _ in clocks)
    streams = []
    for stream, pts, _ in clocks:
        base = Fraction(stream["time_base"])
        streams.append(
            StreamTimeline(
                stream_index=stream["index"],
                original_time_base=rational(base),
                normalized_time_base=rational(base),
                points=tuple(
                    PtsMapping(
                        original_pts=rational(point), normalized_pts=rational(point - origin / base)
                    )
                    for point in pts
                ),
            )
        )
    return TimelineMap(common_origin=rational(origin), streams=tuple(streams))
