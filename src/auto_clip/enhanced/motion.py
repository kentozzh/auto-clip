"""Local shot, foreground and source audio evidence on the original PTS clock."""

from fractions import Fraction

import av
import cv2
import numpy as np

from auto_clip.enhanced.audio_samples import _pcm
from auto_clip.media.timeline import MediaError, fraction, remaining


def _pair(prev, image):
    # Standardized thumbnail. Ignore the lower caption band both for intensity
    # comparisons and when choosing reliable tracked points.
    delta = np.abs(image.astype("float32") - prev)
    delta[111:136] = 0
    a, b = image.astype("float32"), prev.astype("float32")
    a -= a.mean()
    b -= b.mean()
    a[111:136] = b[111:136] = 0
    norm = np.sqrt((a * a).mean() * (b * b).mean())
    corr = (a * b).mean() / max(.00001, norm)
    row = {"correlation": round(float(corr), 4), "difference": round(float(delta.mean()), 3),
           "changed": round(float((delta > 16).mean()), 4), "features": 0,
           "dx": 0., "dy": 0., "residual": 0., "moving": 0.}
    points = cv2.goodFeaturesToTrack(prev, 100, .01, 4)
    if points is None or len(points) < 5:
        return row
    tracked, status, error = cv2.calcOpticalFlowPyrLK(prev, image, points, None, winSize=(11, 11), maxLevel=2)
    good = (status[:, 0] > 0) & (error[:, 0] < 16)
    for features in (points, tracked):
        good &= (features[:, 0, 1] < 109) | (features[:, 0, 1] > 138)
    flow = tracked[good, 0, :] - points[good, 0, :]
    if len(flow) and np.isfinite(flow).all():
        # A uniform camera pan is not evidence of foreground action.
        dx, dy = np.median(flow, axis=0)
        residual = np.linalg.norm(flow - [dx, dy], axis=1)
        row.update(dx=round(float(dx), 3), dy=round(float(dy), 3), features=len(flow),
                   residual=round(float(np.percentile(residual, 85)), 3),
                   moving=round(float((residual > 1.5).mean()), 4))
    return row


def measure(source, start_ms, end_ms, deadline):
    """Return one measurement per adjacent pair with the second frame's true timestamp."""
    origin = fraction(source.timeline.common_origin)
    path = source.episode.asset.path
    rows = []
    prev = None
    previous_at = start_ms
    with av.open(str(path), timeout=remaining(deadline)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 3
        stream.thread_type = "AUTO"
        seek = int((origin + Fraction(start_ms, 1000)) / stream.time_base)
        container.seek(seek, stream=stream, backward=True)
        for frame in container.decode(stream):
            remaining(deadline)
            if frame.pts is None:
                raise ValueError("missing_video_pts")
            at = round((frame.pts * frame.time_base - origin) * 1000)
            if at < start_ms:
                continue
            if at >= end_ms:
                break
            image = frame.to_ndarray(format="gray", width=108, height=192)[6:174, 6:102]
            if prev is not None:
                if not 0 < at - previous_at <= 100:
                    raise ValueError("discontinuous_video_pts")
                rows.append({"at": at, **_pair(prev, image)})
            prev = image
            previous_at = at
    return rows


def _shot(row):
    return row["correlation"] < .4 and row["changed"] > .35 and row["difference"] >= 16


def _active(row):
    return (row["features"] >= 18 and row["correlation"] >= .62 and row["residual"] >= 1.6
            and .18 <= row["moving"] <= .65 and .03 < row["changed"] < .45)


def _burst(rows, ms):
    # Only when the cut truncates a newly established, independently moving
    # foreground. The hard cut itself never counts as a motion measurement.
    starts = [i for i, r in enumerate(rows) if 0 < ms - r["at"] <= 320 and _shot(r)]
    if len(starts) != 1:
        return None
    pos = starts[0]
    stop = next((i for i in range(pos + 1, len(rows)) if _shot(rows[i])), None)
    if stop is None or rows[stop]["at"] - ms < 200:
        return None
    inside = rows[pos + 1:stop]
    moving = []
    for r in inside:
        if r["at"] > ms + 80:
            break
        if _active(r):
            moving.append(r)
            if len(moving) >= 3 and moving[-1]["at"] - moving[0]["at"] >= 60:
                break
        else:
            moving.clear()
    if (len(moving) < 3 or moving[-1]["at"] - moving[0]["at"] < 60
            or not -160 <= moving[-1]["at"] - ms <= 80):
        return None
    peak = max(moving, key=lambda r: r["residual"])
    return rows[pos], moving, peak, rows[stop], inside


def _release(pcm, start, ms, peak, stop, inside):
    """Require an independent, transient energy rise and a settled in-shot exit."""
    if pcm is None or not np.isfinite(pcm).all():
        return None
    # The source sampler is mono 8 kHz. Use 20 ms windows on that clock.
    energy = 10 * np.log10(1e-12 + np.square(pcm.reshape(-1, 160)).mean(axis=1))
    stamps = start + np.arange(len(energy)) * 20
    zone = np.flatnonzero((stamps >= max(ms - 60, peak)) & (stamps <= min(stop - 120, peak + 400)))
    if not len(zone):
        return None
    i = int(zone[energy[zone].argmax()])
    if i < 10 or energy[i] < -32:
        return None
    # Compare with the lead-in before the proposed cut. The strongest block
    # often occurs well inside a burst, after its onset.
    before = min(int(stamps[i]), ms)
    background = np.median(energy[(stamps >= before - 160) & (stamps < before)])
    if energy[i] - background < 6 or np.count_nonzero(energy[i - 3:i + 4] >= background + 4) < 2:
        return None
    # Avoid moving into the next shot, another moving foreground or a resumed
    # loud interval. Never release on the sound transient itself.
    for n, frame in enumerate(inside):
        at = frame["at"]
        if at < max(stamps[i] + 120, ms + 60) or at > stop - 80 or n == 0:
            continue
        if any(row["features"] < 18 or row["residual"] > 1.35 or row["moving"] > .15
               or row["correlation"] < .92 for row in inside[n - 1:n + 1]):
            continue
        nearby = energy[(stamps >= at - 20) & (stamps <= at + 40)]
        if len(nearby) >= 3 and max(nearby) <= energy[i] - 8:
            return {"release_ms": at, "release": frame,
                    "sound_ms": int(stamps[i]), "sound_db": round(float(energy[i]), 2),
                    "contrast_db": round(float(energy[i] - background), 2),
                    "release_max_db": round(float(max(nearby)), 2)}
    return None


def probe(source, ms, deadline):
    """Find a truncated movement and acoustic tail near a proposed exit, never a semantic label."""
    start, end = ms - 640, ms + 1000
    data = {"status": "insufficient", "edge_ms": ms}
    if start < 0 or not deadline:
        return data | {"reason": "incomplete_window"}
    try:
        rows = measure(source, start, end, deadline)
        burst = _burst(rows, ms)
        if not burst:
            return data | {"reason": "no_unique_motion"}
        shot, moving, peak, stop, inside = burst
        data.update(start_ms=shot["at"], peak_ms=peak["at"], next_shot_ms=stop["at"],
                    shot=shot, movement=moving, next_shot=stop)
        pcm = _pcm(source.episode.asset.path, fraction(source.timeline.common_origin)
                   + Fraction(start, 1000), end - start, deadline)
        release = _release(pcm, start, ms, peak["at"], stop["at"], inside)
        if not release:
            return data | {"reason": "no_safe_sound_release"}
        return data | release | {"status": "confirmed"}
    except MediaError as error:
        if error.code in {"input_invalid", "source_identity_changed"}:
            raise
        return data | {"reason": error.code}
    except (OSError, ValueError, IndexError, TypeError, cv2.error) as error:
        return data | {"reason": type(error).__name__}
