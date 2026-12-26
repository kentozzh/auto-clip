"""Check the waveform of a retained ASR utterance against the delivered audio track."""

from datetime import datetime
from fractions import Fraction
from itertools import chain
from pathlib import Path

import av
import numpy as np

from auto_clip.media.timeline import MediaError, fraction, remaining
from auto_clip.models import BundleRenderSegment, PreparedMedia

_RATE = 8000
_LAG_MS = 80
_MIN_RMS = 0.0005
_MIN_CORRELATION = 0.80
_MIN_PROBE_MS = 200


def event_scope(part, start_ms, end_ms):
    """Use a longer same-run alignment for cues shorter than 100 ms."""
    duration = end_ms - start_ms
    if duration >= _MIN_PROBE_MS:
        return {"scope": "event", "event_ms": [start_ms, end_ms], "independent": True}
    info = {"scope": "event_with_context", "event_ms": [start_ms, end_ms], "independent": False}
    tiny = duration < 100
    window = 400 if tiny else _MIN_PROBE_MS
    if (duration < 50 or part.source_end_ms - part.source_start_ms < window
            or tiny and min(start_ms - part.source_start_ms, part.source_end_ms - end_ms) < _LAG_MS):
        return {**info, "reason": "too_short"}
    left = max(part.source_start_ms, start_ms - (window - duration) // 2)
    left = min(left, part.source_end_ms - window)
    return {**info, "context_ms": [left, left + window]}


def _pcm(path, start, length_ms, deadline_at):
    """Read absolute PTS, leaving missing packets unfilled rather than collapsing gaps."""
    size = length_ms * _RATE // 1000
    pcm = np.full(size, np.nan)
    with av.open(str(path), timeout=remaining(deadline_at)) as container:
        track = container.streams.audio[0]
        # Preroll for AAC and the resampler. Seek in native stream ticks.
        seek = int((start - Fraction(1, 2)) / track.time_base)
        if seek > (track.start_time or 0):
            container.seek(seek, stream=track, backward=True)
        resample = av.AudioResampler(format="flt", layout="mono", rate=_RATE)
        native_end = None
        block_end = None
        # Flush any delayed resampler samples at EOF for an utterance ending there.
        for frame in chain(container.decode(track), (None,)):
            remaining(deadline_at)
            jitter = False
            if frame is not None:
                if frame.pts is None or not frame.sample_rate or not frame.time_base:
                    return None
                start_pts = frame.pts * frame.time_base
                tick = Fraction(1, frame.sample_rate)
                jitter = (native_end is not None and frame.sample_rate > _RATE
                          and 0 < start_pts - native_end <= tick)
                native_end = start_pts + frame.samples * tick
            for block in resample.resample(frame):
                if block.pts is None:
                    return None
                offset = round((block.pts * block.time_base - start) * _RATE)
                left, right = max(0, offset), min(size, offset + block.samples)
                if left < right:
                    pcm[left:right] = block.to_ndarray()[0, left - offset:right - offset]
                    # One native tick can round up to an entire output sample.
                    # Interpolate only that interior point, never an edge, a
                    # larger native gap or a missing packet. Keep absolute PTS.
                    if jitter and offset >= 2 and block_end == offset - 1:
                        pcm[offset - 1] = (pcm[offset - 2] + pcm[offset]) / 2
                block_end = offset + block.samples
                jitter = False
                if right == size:
                    return pcm if np.isfinite(pcm).all() else None
    return None


def _match(source, target, before_ms):
    """Normalized cross-correlation with a separate energy for each candidate offset."""
    source = source - source.mean()
    n = len(source)
    power = source @ source
    data = {"source_rms": round(float(np.sqrt(power / n)), 7)}
    if power < n * _MIN_RMS**2:
        return {**data, "status": "insufficient", "reason": "quiet_source"}
    size = 1 << (len(target) + n - 2).bit_length()
    cross = np.fft.irfft(
        np.fft.rfft(target, size) * np.fft.rfft(source, size).conj(), size,
    )[:len(target) - n + 1]
    sums = np.cumsum(np.r_[0., target])
    squares = np.cumsum(np.r_[0., target**2])
    energy = np.maximum(0., squares[n:] - squares[:-n] - (sums[n:] - sums[:-n])**2 / n)
    if not energy.max():
        return {**data, "status": "mismatch", "reason": "silent_output",
                "output_rms": 0., "correlation": 0.}
    corr = cross / np.maximum(1e-12, np.sqrt(power * energy))
    peak = int(corr.argmax())
    score = float(np.clip(corr[peak], -1., 1.))
    return {
        **data, "output_rms": round(float(np.sqrt(energy[peak] / n)), 7),
        "correlation": round(score, 6), "lag_ms": peak * 1000 / _RATE - before_ms,
        "status": "matched" if score >= _MIN_CORRELATION else "mismatch",
    }


def sample_speech(
    output: Path, media: PreparedMedia, part: BundleRenderSegment,
    start_ms: int, end_ms: int, deadline_at: datetime,
) -> dict:
    """Probe a single fully retained ASR interval on the source's common-origin clock."""
    info = {"status": "insufficient", "correlation": None, "lag_ms": None, "sample_rate": _RATE}
    if part.source_hash != media.source.sha256:
        return {**info, "reason": "wrong_source"}
    if not part.source_start_ms <= start_ms < end_ms <= part.source_end_ms:
        return {**info, "reason": "outside_segment"}
    info.update(event_scope(part, start_ms, end_ms))
    if "reason" in info:
        return info
    begin, end = info.get("context_ms", info["event_ms"])
    if info["independent"] and end - begin >= _MIN_PROBE_MS + 2 * _LAG_MS:
        # Preserve the existing centered probe and both search margins on longer lines.
        length = min(end - begin, 1400) - 2 * _LAG_MS
        begin = (start_ms + end_ms - length) // 2
        end = begin + length
    before = min(_LAG_MS, begin - part.source_start_ms)
    after = min(_LAG_MS, part.source_end_ms - end)
    at = part.output_start_ms + begin - part.source_start_ms
    origin = fraction(media.timeline.common_origin)
    info.update(source_ms=begin, output_ms=at, length_ms=end - begin,
                search_ms=[-before, after])
    try:
        source = _pcm(media.source.path, origin + Fraction(begin, 1000), end - begin, deadline_at)
        target = _pcm(output, Fraction(at - before, 1000), end - begin + before + after, deadline_at)
        remaining(deadline_at)
        if source is None or target is None:
            return {**info, "reason": "incomplete_audio"}
        result = _match(source, target, before)
        if not info["independent"] and result["status"] == "matched":
            # The surrounding sound establishes the alignment only. Recheck the
            # actual utterance at precisely that lag, with no second search.
            left = (start_ms - begin) * _RATE // 1000
            right = (end_ms - begin) * _RATE // 1000
            shift = round((before + result["lag_ms"]) * _RATE / 1000)
            core = _match(source[left:right], target[left + shift:right + shift], 0)
            if core["status"] == "matched" and core["output_rms"] < _MIN_RMS:
                core.update(status="insufficient", reason="quiet_output")
            if end_ms - start_ms < 100 and core["status"] == "matched" and (
                min(result["correlation"], core["correlation"]) < .90 or abs(result["lag_ms"]) > 20
            ):
                core.update(status="insufficient", reason="ambiguous_short_alignment")
            result["event"] = core
            if core["status"] != "matched":
                result.update(status=core["status"], reason=core.get("reason", "event_waveform"))
        remaining(deadline_at)
        return {**info, **result}
    except MediaError as error:
        return {**info, "reason": error.code}
    except (OSError, IndexError, ValueError, av.FFmpegError):
        return {**info, "reason": "audio_unavailable"}
