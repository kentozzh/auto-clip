"""Measure speech tails and the opposite side of an already verified in-line cut."""

from fractions import Fraction
from itertools import pairwise

import numpy as np

from auto_clip.enhanced.arc import _probabilities
from auto_clip.enhanced.audio_samples import _pcm
from auto_clip.media.timeline import MediaError, fraction, remaining


def _room(source, context, target):
    edge = context.ms
    low, high = sorted((edge, target))
    if (context.errors or high - low > context.radius_ms - 100
            or any(low <= t <= high for t in context.shot_ms)):
        return False
    lines = (*source.transcript.utterances, *source.transcript.words, *context.dialogue)
    return not any(line.start_ms < high and low < line.end_ms for line in lines)


def _release(pcm, probabilities, offset):
    # The local VAD consumes 32 ms blocks. Require uninterrupted speech past
    # ordinary smoothing handles, then both a sustained decay and a quieter tail.
    at = offset // 32
    voice = probabilities[at - 2:at + 8]
    if len(voice) < 10 or min(voice) < .75:
        return None
    power = np.square(pcm)
    peak = max(power[t * 8:(t + 40) * 8].mean() for t in range(offset - 160, offset + 160, 40))
    if peak < 1e-4:
        return None
    for i in range(at + 8, at + 21):
        levels = probabilities[i:i + 4]
        if len(levels) != 4 or max(levels) > .5:
            continue
        ms = i * 32
        tail = power[(ms - 80) * 8:(ms + 80) * 8].mean()
        drop = float(10 * np.log10(peak / max(1e-12, tail)))
        if drop >= 6:
            return {"kind": "voice_tail", "decay_ms": ms - offset, "drop_db": round(drop, 2),
                    "min_speech": round(min(voice), 4), "max_tail": round(max(levels), 4)}
    return None


def _lead(probabilities, offset):
    # The previous exit is fixed inside a verified pause. Keep the opposite
    # lead-in quiet with speech resuming shortly afterwards.
    at = offset // 32
    quiet = probabilities[at - 3:at + 4]
    if len(quiet) == 7 and max(quiet) <= .25 and any(p >= .75 for p in probabilities[at + 4:at + 18]):
        return {"kind": "quiet_entry", "max_tail": round(max(quiet), 4)}
    return None


def _requests(source, left, right, turn):
    start, end = right.source_start_ms, left.source_end_ms
    lines = source.transcript.utterances
    if (turn and turn["sha256"] == left.source_hash and turn["entry"]["edge_ms"] == left.source_start_ms
            and turn["exit"]["edge_ms"] == end):
        exit_ = turn["exit"]
        a, b = exit_["quiet_ms"]
        if (a + 96 <= end <= b - 128 and exit_["max_voice_probability"] <= .15
                and any(0 <= u.start_ms - start < 80 for u in lines)):
            return "in", start
        return None
    # Restrict work to unusually short utterance runs or a question followed
    # by a long jump. Never extend an ASR row that is already only partial.
    speech = [u for u in lines if u.start_ms < end and u.end_ms > left.source_start_ms]
    if (speech and 0 <= end - speech[-1].end_ms <= 40
            and (end - left.source_start_ms <= 3600 or speech[-1].text.rstrip().endswith("?"))
            and not any(u.start_ms < end + 2800 and end < u.end_ms for u in lines)):
        return "out", end
    return None


def _probe(source, context, side, deadline):
    edge = context.ms
    start = max(0, edge // 32 * 32 - 3200)
    if edge - start < 160 or not _room(source, context, edge + (240 if side == "out" else -80)):
        return None
    pcm = _pcm(source.episode.asset.path, fraction(source.timeline.common_origin) + Fraction(start, 1000),
               4096, deadline)
    if pcm is None or not np.isfinite(pcm).all():
        return None
    levels = _probabilities(pcm, deadline)
    if not all(0 <= p <= 1 for p in levels):
        return None
    if side == "out":
        row = _release(pcm, levels, edge - start)
        if not row:
            return None
        target = next((t for t in source.frame_axis.ms if edge + row["decay_ms"] <= t <= edge + 640), None)
    else:
        row = _lead(levels, edge - start)
        if not row:
            return None
        target = next((t for t in reversed(source.frame_axis.ms) if edge - 120 <= t <= edge - 80), None)
    if target is None or not _room(source, context, target):
        return None
    return row | {"target_ms": target}


def measure(plan, sources, contexts, deadline, arc):
    """Only make local suggestions. The caller retains final budget and cut authority."""
    report = {"edges": [], "skipped": []}
    if not deadline:
        return report
    by_id = {s.episode.episode_id: s for s in sources}
    points = {(p.episode_id, p.ms): p for p in contexts}
    turn = (arc or {}).get(plan.candidate_id, {}).get("turn")
    for index, (left, right) in enumerate(pairwise(plan.render_map.segments)):
        ep = left.episode_id
        source = by_id.get(ep)
        if (ep != right.episode_id or not source or not source.transcript or not source.transcript.trustworthy
                or left.source_hash != right.source_hash or source.episode.asset.sha256 != left.source_hash
                or right.source_start_ms - left.source_end_ms < 3000):
            continue
        request = _requests(source, left, right, turn)
        if not request:
            continue
        side, edge = request
        hint = {"index": index, "episode": ep, "source_hash": left.source_hash, "side": side, "edge_ms": edge}
        context = points.get((ep, edge))
        try:
            remaining(deadline)
            row = _probe(source, context, side, deadline) if context else None
        except MediaError as exc:
            if exc.code in {"input_invalid", "source_identity_changed"}:
                raise
            report["skipped"].append(hint | {"reason": exc.code})
            continue
        except Exception as exc:  # noqa: BLE001
            # Local ONNX providers report missing weights and unsupported ops
            # via provider-specific exceptions. Never alter a cut on failure.
            report["skipped"].append(hint | {"reason": type(exc).__name__})
            continue
        if row:
            report["edges"].append(hint | row)
        else:
            report["skipped"].append(hint | {"reason": "insufficient_evidence"})
    return report
