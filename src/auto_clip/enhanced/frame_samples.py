"""Check that a particular source event survived rendering on the correct output clock."""

from contextlib import ExitStack
from datetime import datetime
from fractions import Fraction
from math import floor
from pathlib import Path

import av
import cv2
import numpy as np

from auto_clip.editing.output_first import FPS
from auto_clip.enhanced.audio_samples import event_scope
from auto_clip.media.render import _fit
from auto_clip.media.source_check import _expected_image
from auto_clip.media.timeline import MediaError, fraction, remaining
from auto_clip.models import PreparedMedia

_MAX_MAE = 12
_MIN_DISTINCT = 3


class FrameReaders(ExitStack):
    """One decoder per file for a single review. Never share open files between jobs."""

    def __init__(self):
        super().__init__()
        self._streams = {}
        self.callback(self._streams.clear)

    def read(self, path, targets, deadline):
        remaining(deadline)
        if path not in self._streams:
            container = self.enter_context(av.open(str(path), timeout=remaining(deadline)))
            self._streams[path] = _VideoReader(container)
        return self._streams[path].read(targets, deadline)


class _VideoReader:
    def __init__(self, container):
        self.container = container
        self.stream = container.streams.video[0]
        self.stream.thread_type = "FRAME"
        self.stream.thread_count = 3
        self.lookahead = None

    def read(self, targets, deadline):
        # The first frame *after* the last target is still useful for the next
        # event. Restart on overlaps, EOF or gaps too long to decode cheaply.
        stream = self.stream
        previous = self.lookahead
        self.lookahead = None
        if previous is None or not 0 <= targets[0] - previous[0] <= 2:
            self.container.seek(floor(targets[0] / stream.time_base), stream=stream, backward=True)
            remaining(deadline)
            self.frames = self.container.decode(video=0)
            previous = None
        samples = []
        for frame in self.frames:
            remaining(deadline)
            if frame.pts is None:
                raise ValueError("Missing presentation time")
            now = frame.pts * frame.time_base
            if previous and now <= previous[0]:
                raise ValueError("Nonmonotonic presentation time")
            while len(samples) < len(targets) and targets[len(samples)] < now:
                samples.append(previous)
            if len(samples) == len(targets):
                self.lookahead = now, frame
                break
            previous = now, frame
        while len(samples) < len(targets):
            target = targets[len(samples)]
            if not previous:
                samples.append(None)
                continue
            time, frame = previous
            until = time + (getattr(frame, "duration", None) or 0) * frame.time_base
            samples.append(previous if time <= target < until else None)
        return (stream.width, stream.height), samples


def _frames(path, targets, deadline):
    with FrameReaders() as readers:
        return readers.read(path, targets, deadline)


def _thumbnail(rgb, canvas, fit):
    # Black padding can otherwise dominate MAE for mixed portrait/landscape sources.
    left, top = (canvas[0] - fit[0]) // 2, (canvas[1] - fit[1]) // 2
    image = rgb[top:top + fit[1], left:left + fit[0]]
    return cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA).astype(np.int16)


def _compare(output, media, part, start_ms, end_ms, deadline, *, divisions=6, readers=None):
    origin = fraction(media.timeline.common_origin)
    base = fraction(part.source_time_base)
    first, last = (fraction(pts) * base for pts in (part.source_start_pts, part.source_end_pts))
    if (
        abs((first - origin) * 1000 - part.source_start_ms) > 2
        or abs((last - origin) * 1000 - part.source_end_ms) > 2
    ):
        raise ValueError("Source timing conflict")
    offset = Fraction(part.output_start_ms, 1000)
    start = offset + Fraction(start_ms - part.source_start_ms, 1000)
    step = Fraction(end_ms - start_ms, 1000 * divisions)
    read = readers.read if readers is not None else _frames
    canvas, rendered = read(output, [start + i * step for i in range(1, divisions)], deadline)
    # Use the actual output PTS, not a nominal frame number or the requested clock.
    points = {t: image for t, image in filter(None, rendered) if start <= t < start + step * divisions}
    if not points:
        return []
    # fps=30 runs before concat. Keep the event window on the plan clock,
    # but subtract a frame-aligned video start from the decoded output PTS.
    # Even 1/3 ms of rounding up would otherwise pick the preceding source frame.
    video_start = Fraction((part.output_start_ms * FPS + 500) // 1000, FPS)
    targets = [first + t - video_start for t in points]
    _, raw = read(media.source.path, targets, deadline)
    fit = _fit(media, canvas)
    seen = set()
    records = []
    for (clock, image), expected, sample in zip(points.items(), targets, raw, strict=True):
        remaining(deadline)
        if not sample:
            continue
        pts, frame = sample
        source_ms = (pts - origin) * 1000
        if (pts in seen or not first <= pts < last
                or not start_ms <= source_ms < end_ms):
            continue
        seen.add(pts)
        source = _expected_image(frame.to_ndarray(format="rgb24"), media, canvas)
        reference = _thumbnail(source, canvas, fit)
        actual = _thumbnail(image.to_ndarray(format="rgb24"), canvas, fit)
        error = float(np.abs(reference - actual).mean())
        records.append({
            "source_ms": round(float(source_ms), 3),
            "expected_source_ms": round(float((expected - origin) * 1000), 3),
            "output_ms": round(float(clock * 1000), 3),
            "mae": round(error, 4), "match": error <= _MAX_MAE,
        })
    return records


def sample_event(
    output: Path, media: PreparedMedia, part, start_ms: int, end_ms: int, deadline_at: datetime,
    *, readers: FrameReaders | None = None,
) -> dict:
    """Verify distinct source frames, including actual in-event frames for tiny cues."""
    result = {"status": "insufficient", "reason": "", "frames": [], "matches": 0}
    try:
        remaining(deadline_at)
        if media.source.sha256 != part.source_hash:
            return {**result, "reason": "source_identity"}
        if not part.source_start_ms <= start_ms < end_ms <= part.source_end_ms:
            return {**result, "reason": "outside_segment"}
        scope = event_scope(part, start_ms, end_ms)
        result.update(scope)
        if scope.get("reason"):
            return result
        begin, end = scope.get("context_ms", scope["event_ms"])
        records = _compare(output, media, part, begin, end, deadline_at,
                           divisions=6 if scope["independent"] else 12, readers=readers)
        remaining(deadline_at)
    except MediaError as error:
        return {**result, "reason": error.code}
    except (av.error.FFmpegError, cv2.error, OSError, ValueError, IndexError, ArithmeticError):
        return {**result, "reason": "decode_failed"}
    matches = sum(r["match"] for r in records)
    result.update(frames=records, matches=matches)
    if not scope["independent"]:
        offset = part.output_start_ms - part.source_start_ms
        for row in records:
            row["in_event"] = (
                start_ms <= row["source_ms"] < end_ms
                and start_ms <= row["output_ms"] - offset < end_ms
            )
        core = [r for r in records if r["in_event"]]
        result["event_matches"] = sum(r["match"] for r in core)
        if not core:
            return {**result, "reason": "no_event_frame"}
        if not all(r["match"] for r in core):
            return {**result, "status": "mismatch", "reason": "event_frame"}
    if matches >= _MIN_DISTINCT:
        result.update(status="matched")
    elif len(records) - matches >= _MIN_DISTINCT:
        result.update(status="mismatch", reason="frame_content")
    else:
        result.update(reason="insufficient_frames")
    return result
