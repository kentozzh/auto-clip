"""Read bounded, independent subtitle observations from original frames in one CPU worker."""

import json
import os
from bisect import bisect_left
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from auto_clip.enhanced import ocr
from auto_clip.enhanced.boundaries import _OCR_SLOT
from auto_clip.jobs.cache import content_key
from auto_clip.jobs.store import StaleLeaseError
from auto_clip.media.timeline import MediaError, remaining, run_tool, sha256

_STAGE = "enhanced-frame-ocr"


def _targets(sources, targets):
    by_id = {s.episode.episode_id: s for s in sources}
    accepted = defaultdict(set)
    total = 0
    for ep, ms in targets:
        if total >= 48:
            break
        if ep not in by_id or type(ms) is not int:
            continue
        source = by_id[ep]
        bounds = source.video_presentation
        if not bounds.start_ms <= ms < bounds.end_ms or len(accepted[ep]) >= 12:
            continue
        if ms not in accepted[ep]:
            accepted[ep].add(ms)
            total += 1
    for ep, points in accepted.items():
        source = by_id[ep]
        axis = source.frame_axis
        # The last boundary is EOF, not a frame. Nearby requests may identify one PTS.
        grouped = defaultdict(list)
        for ms in sorted(points):
            right = bisect_left(axis.ms, ms, hi=len(axis.ms) - 1)
            options = [i for i in (right, right - 1) if 0 <= i < len(axis.ms) - 1]
            if options:
                nearest = min(options, key=lambda i: abs(axis.ms[i] - ms))
                if abs(axis.ms[nearest] - ms) <= 250:
                    grouped[nearest].append((ep, ms))
        if grouped:
            yield source.episode.asset, [
                (str(axis.pts[i] * axis.base), axis.ms[i], refs) for i, refs in grouped.items()
            ]


def _lines(raw):
    if not isinstance(raw, (tuple, list)) or len(raw) > 64:
        return None
    result = []
    for item in raw:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            return None
        text, score = item
        if (not isinstance(text, str) or not 0 < len(text.strip()) <= 512
                or type(score) not in (float, int) or not 0 <= score <= 1):
            return None
        result.append((text.strip(), float(score)))
    return tuple(result)


def _run(tasks, deadline):
    if remaining(deadline) < 2:
        return []
    # Leave time for the worker to return any samples already recognized.
    output = run_tool([
        str(ocr._paths(None)[0]), "-I", "-B", "-W", "ignore", str(Path(ocr.__file__).resolve()),
        "--frames", str(deadline.timestamp() - 2), json.dumps(tasks, separators=(",", ":")),
    ], deadline, env=os.environ | {
        "GLOG_minloglevel": "2", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    })
    return json.loads(output.strip().splitlines()[-1])


def _verify(asset, deadline):
    try:
        intact = sha256(asset.path, deadline) == asset.sha256
    except OSError:
        intact = False
    if not intact:
        raise MediaError("source_identity_changed", "Source changed during frame sampling")


def read_frames(sources, targets, *, deadline_at, cache=None, lease=None):
    """Return requested (episode, ms) -> (actual source ms, ordered text/confidence pairs)."""
    result, tasks, pending, assets = {}, [], [], []
    try:
        deadline = min(deadline_at, datetime.now(UTC) + timedelta(seconds=50))
        remaining(deadline)
        weights = ocr.model_key()
        if weights == "unavailable":
            return result
        for asset, frames in _targets(sources, targets):
            _verify(asset, deadline)
            entries = []
            for stamp, actual, refs in frames:
                remaining(deadline)
                key = content_key(_STAGE, {
                    "scope": cache.scope if cache else None, "source": asset.sha256,
                    "pts_seconds": stamp, "weights": weights, "crop": "lower-half-v1",
                })
                hit = cache.get(_STAGE, key) if cache else None
                lines = _lines(hit.get("lines")) if isinstance(hit, dict) else None
                if lines is not None and hit.get("stamp") == stamp:
                    result.update(dict.fromkeys(refs, (actual, lines)))
                    continue
                entries.append((len(pending), stamp))
                pending.append((stamp, actual, refs, key))
            if entries:
                assets.append(asset)
                tasks.append((str(asset.path.resolve()), entries))
        if not tasks or not _OCR_SLOT.acquire(timeout=min(1, remaining(deadline))):
            return result
        try:
            rows = _run(tasks, deadline)
        finally:
            _OCR_SLOT.release()
        for asset in assets:
            _verify(asset, deadline)
        for row in rows:
            remaining(deadline)
            if not isinstance(row, list) or len(row) != 3:
                continue
            i, observed, values = row
            if type(i) is not int or not 0 <= i < len(pending):
                continue
            stamp, actual, refs, key = pending[i]
            lines = _lines(values)
            if observed != stamp or lines is None:
                continue
            result.update(dict.fromkeys(refs, (actual, lines)))
            if cache and lease:
                cache.put(lease, _STAGE, key, {"stamp": stamp, "lines": lines})
    except StaleLeaseError:
        raise
    except MediaError as exc:
        if exc.code in {"source_identity_changed", "input_invalid"}:
            raise
    except (ValueError, IndexError, OSError, TypeError, RuntimeError, KeyError):
        pass
    return result
