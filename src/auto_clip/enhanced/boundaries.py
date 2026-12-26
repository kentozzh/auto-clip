"""Read only the source neighbourhood of a proposed cut. Never manufacture a timecode."""

import threading
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from itertools import pairwise

import av
import numpy as np

from auto_clip.enhanced.contracts import CutContext
from auto_clip.jobs.cache import content_key
from auto_clip.jobs.store import StaleLeaseError
from auto_clip.media.timeline import fraction, remaining
from auto_clip.models import MsInterval

_OCR_SLOT = threading.Lock()
_WINDOW = 3000
_MAX_OCR_WINDOWS = 4


def _signals(source, ms, deadline_at, radius=750):
    """Downsample decoded frames, preserving presentation timestamps including VFR."""
    origin = fraction(source.timeline.common_origin)
    start, end = max(0, ms - radius), ms + radius
    shots, quiet = [], []
    previous = None
    with av.open(str(source.episode.asset.path)) as container:
        container.seek(int((origin + Fraction(start, 1000)) * av.time_base), backward=True)
        streams = [container.streams.video[0], *list(container.streams.audio)[:1]]
        done = set()
        for frame in container.decode(*streams):
            remaining(deadline_at)
            if frame.pts is None:
                continue
            at = round((frame.pts * frame.time_base - origin) * 1000)
            if at < start:
                continue
            if at >= end:
                done.add(type(frame))
                if len(done) == len(streams):
                    break
                continue
            if isinstance(frame, av.VideoFrame):
                image = frame.reformat(width=64, height=48, format="gray").to_ndarray()
                if previous is not None and np.mean(np.abs(image.astype("int16") - previous)) > 38:
                    shots.append(at)
                previous = image
            elif frame.sample_rate:
                pcm = frame.to_ndarray()
                scale = 1.0 if pcm.dtype.kind == "f" else 2 ** (pcm.dtype.itemsize * 8 - 1)
                audio = pcm.astype("float32") / scale
                if pcm.dtype.kind == "u":
                    audio -= 1.0
                if np.mean(np.square(audio)) < 0.0001:
                    until = at + round(frame.samples * 1000 / frame.sample_rate)
                    if quiet and at <= quiet[-1][1] + 1:
                        quiet[-1][1] = until
                    else:
                        quiet.append([at, until])
    silence = tuple(MsInterval(start_ms=a, end_ms=b) for a, b in quiet if b - a >= 100)
    return tuple(shots), silence


def _recognize(source, ms, deadline_at, cache, lease, ocr_env):
    from auto_clip.enhanced.ocr import align_window, model_key, scan_window

    key = content_key("enhanced-ocr-window-v2", {
        "source": source.episode.asset.sha256, "ms": ms, "radius": _WINDOW,
        "weights": model_key(ocr_env),
    })
    # Cache raw lines only. ASR context and episode IDs can differ between windows.
    hit = cache.get("enhanced-ocr", key) if cache else None
    if hit is not None:
        return align_window(source, hit["lines"])
    if not _OCR_SLOT.acquire(timeout=min(1, remaining(deadline_at))):
        raise TimeoutError
    try:
        hit = cache.get("enhanced-ocr", key) if cache else None
        if hit is None:
            lines = scan_window(source, ms, deadline_at=deadline_at, ocr_env=ocr_env)
            if cache and lines is not None:
                cache.put(lease, "enhanced-ocr", key, {"lines": lines})
        else:
            lines = hit["lines"]
    finally:
        _OCR_SLOT.release()
    return align_window(source, lines)


def _probe_order(plans, priority):
    # Under load, cover one side of every shortlisted join before spending
    # time on the other side, first/last frames and competing candidates.
    points = {}
    if priority:
        joins = tuple(pairwise(priority.render_map.segments))
        for left, right in joins:
            points[right.episode_id, right.source_start_ms] = 750
        for left, right in joins:
            points[left.episode_id, left.source_end_ms] = 750
    for plan in plans:
        for part in plan.render_map.segments:
            radius = 1600 if part.source_end_ms - part.source_start_ms < 3000 else 750
            for edge in (part.source_start_ms, part.source_end_ms):
                key = part.episode_id, edge
                points[key] = max(points.get(key, 0), radius)
    return points


def inspect_cuts(sources, plans, dialogue, *, deadline_at, cache=None, lease=None, ocr_env=None,
                 priority=None):
    by_id = {s.episode.episode_id: s for s in sources}
    points = _probe_order(plans, priority)
    result = []
    # Probe motion and audio first, so one slow OCR subprocess cannot starve later cuts.
    for (episode, ms), radius in points.items():
        if datetime.now(UTC) >= deadline_at:
            break
        source = by_id[episode]
        nearby = tuple(row for row in dialogue if row.episode_id == episode
                       and row.start_ms < ms + _WINDOW and row.end_ms > ms - _WINDOW)
        track = any("subtitle_track" in line.sources for line in nearby)
        key = content_key("enhanced-boundaries", {
            "source": source.episode.asset.sha256, "ms": ms, "radius_ms": radius,
        })
        errors = ()
        try:
            hit = cache.get("enhanced-boundaries", key) if cache else None
            if hit is None:
                shots, silence = _signals(source, ms, deadline_at, radius)
                if cache:
                    cache.put(lease, "enhanced-boundaries", key, {
                        "shots": shots, "silence": [v.model_dump() for v in silence],
                    })
            else:
                shots = tuple(hit["shots"])
                silence = tuple(MsInterval.model_validate(v) for v in hit["silence"])
        except StaleLeaseError:
            raise
        except (OSError, ValueError, RuntimeError, IndexError):
            shots, silence, errors = (), (), ("signals_unavailable",)
        result.append(CutContext(
            episode_id=episode, ms=ms, radius_ms=radius, dialogue=nearby,
            origin="subtitle_track" if track else "asr" if nearby else "unknown",
            shot_ms=shots, silence=silence, errors=errors,
        ))
    scans = 0
    cutoff = min(deadline_at, datetime.now(UTC) + timedelta(seconds=30))
    for i, point in enumerate(result):
        if scans >= _MAX_OCR_WINDOWS or datetime.now(UTC) >= cutoff:
            break
        if point.origin == "subtitle_track":
            continue
        if point.dialogue and all(
            line.alignment != "conflict" and not line.start_ms < point.ms < line.end_ms
            for line in point.dialogue
        ):
            continue
        scans += 1
        try:
            lines = _recognize(by_id[point.episode_id], point.ms, cutoff, cache, lease, ocr_env)
        except StaleLeaseError:
            raise
        except (OSError, ValueError, RuntimeError):
            result[i] = point.model_copy(update={"errors": (*point.errors, "ocr_unavailable")})
        else:
            if lines:
                result[i] = point.model_copy(update={
                    "origin": "local_ocr", "dialogue": (*point.dialogue, *lines),
                })
    return tuple(result)
