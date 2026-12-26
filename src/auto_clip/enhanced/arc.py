"""Make room for a missing scene opening using two independently verified turn boundaries."""

import hashlib
from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache
from itertools import groupby
from threading import Lock

import numpy as np

from auto_clip.editing.output_first import MAX_MS, TARGET_MS, _cuts_from_plan, _mapping
from auto_clip.enhanced.audio_samples import _pcm
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.decisions import compile_option
from auto_clip.enhanced.narrative import _CONNECTIVE, _placed
from auto_clip.enhanced.subtitles import words
from auto_clip.media.boundaries import DEFAULT_MODEL
from auto_clip.media.timeline import MediaError, fraction, remaining


@lru_cache(maxsize=1)
def _vad(model_bytes):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    session = ort.InferenceSession(model_bytes, sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    return session, OrderedDict(), Lock()


def _probabilities(pcm, deadline):
    # Bind the cache to the exact weights and normalized model input. Keep only
    # complete probabilities; the recurrent state is always local to one call.
    remaining(deadline)
    session, scores, lock = _vad(DEFAULT_MODEL.read_bytes())
    samples = np.ascontiguousarray(pcm, dtype="f")
    key = hashlib.sha256(samples).digest()
    remaining(deadline)
    with lock:
        if key in scores:
            scores.move_to_end(key)
            return list(scores[key])
    state = np.zeros((2, 1, 128), dtype="f")
    buf = np.pad(samples, (32, 0))
    levels = []
    sr = np.array(8000, dtype=np.int64)
    for i in range(0, len(pcm) - 255, 256):
        remaining(deadline)
        value, state = session.run(None, {
            "input": buf[i:i + 288][None, :], "state": state, "sr": sr,
        })
        levels.append(float(value.item()))
    remaining(deadline)
    with lock:
        scores[key] = tuple(levels)
        if len(scores) > 32:
            scores.popitem(last=False)
    return levels


def _pause(word, levels, ticks):
    """Very short tokens sometimes absorb the *preceding* silence in ASR.

    A quiet valley by itself is insufficient. Require speech on both sides
    and a distinct onset in the final portion of the same token.
    """
    start, end = word.start_ms, word.end_ms
    if not 600 <= end - start <= 4000 or len(word.raw_text.strip()) > 7:
        return None
    indices = range((start + 31) // 32, min(len(levels), end // 32))
    for quiet, run in groupby(indices, lambda j: 0 <= levels[j] <= .15):
        if not quiet:
            continue
        group = list(run)
        a, b = group[0], group[-1] + 1
        if (b - a < 9 or not 64 <= end - b * 32 <= 600
                or not any(p >= .75 for p in levels[max(0, a - 14):a])
                or not any(p >= .75 for p in levels[b:end // 32])):
            continue
        possible = [t for t in ticks if a * 32 + 96 <= t <= b * 32 - 128]
        if possible:
            return {"word_id": word.word_id, "word_ms": [start, end], "quiet_ms": [a * 32, b * 32],
                    "edge_ms": possible[-1], "onset_ms": b * 32 - 32,
                    "max_voice_probability": round(max(levels[a:b]), 5)}
    return None


def _turns(source, refs):
    """Look for a fresh address and a subsequent restart after a complete answer."""
    keys = {k.rsplit(":", 1)[1] for k in refs}
    tokens = [w for w in source.transcript.words if w.utterance_id in keys]
    for i, token in enumerate(tokens[:-1]):
        if token.end_ms - token.start_ms < 600:
            continue
        head = token.raw_text.casefold().rstrip(".,!")
        if head not in {"mr", "mrs", "ms", "miss", "sir", "boss", "doctor", "mom", "dad"}:
            continue
        for j in range(i + 3, len(tokens) - 1):
            restart = tokens[j]
            if restart.end_ms - restart.start_ms < 600:
                continue
            phrase = words(" ".join(w.raw_text for w in tokens[j:j + 2]))
            if phrase not in {("no", "wait"), ("but", "wait"), ("wait", "wait"), ("hold", "on")}:
                continue
            if not (tokens[j - 1].raw_text.endswith((".", "!", "?"))
                    or words(" ".join(w.raw_text for w in tokens[j - 3:j])) in {
                        ("no", "one", "else"), ("i", "have", "nothing"),
                    }):
                continue
            yield token, restart


def _gaps(source, group, audit, deadline, frozen):
    pairs = list(_turns(source, group))
    if not pairs:
        return
    path = source.episode.asset
    if frozen is not None:
        for row in frozen.get("gaps", ()):
            if row["sha256"] == path.sha256 and row["scene"] == list(group):
                audit.setdefault("gaps", []).append(row)
                yield row
        return
    stop = max(b.end_ms for _, b in pairs) + 300
    if not deadline or stop > 300000 or not DEFAULT_MODEL.is_file():
        return
    pcm = _pcm(path.path, fraction(source.timeline.common_origin), stop, deadline)
    if pcm is None:
        return
    try:
        levels = _probabilities(pcm, deadline)
    except Exception as error:  # noqa: BLE001
        # onnxruntime uses provider-specific exception classes for a corrupt model.
        audit["vad_error"] = type(error).__name__
        return
    ticks = source.frame_axis.ms
    for first, last in pairs:
        start, end = (_pause(w, levels, ticks) for w in (first, last))
        if start and end:
            item = {"sha256": path.sha256, "scene": list(group), "entry": start, "exit": end}
            audit.setdefault("gaps", []).append(item)
            yield item


def _rebalance(item, planner, sources, policy, record, audit, deadline, frozen):
    plan, anchors = item.plan, item.anchors
    if (item.origin != "enhanced" or not plan.story or len(sources) < 4
            or len(anchors) != len(plan.render_map.segments) or len(anchors) < 4
            or not any(x["kind"] == "antecedent" for x in record.get("unresolved", ()))
            or any(a.setup or a.first not in planner.lines or a.last not in planner.lines for a in anchors)):
        return item
    seen = _placed(planner, plan)
    locked = (planner.x.refs | planner.x.confirmed | planner.continuity.ids | planner.guard.locked)
    locked.update(k for t in record.get("states", ()) for k in t["dialogue_ids"])
    locked.update(k for op in record.get("operations", ()) for k in op["dialogue_ids"])
    for i, anchor in enumerate(anchors[:-2]):
        if not _CONNECTIVE.match(planner.lines[anchor.first][2].strip()):
            continue
        scene = next((g for g in planner.blocks if anchor.first in g), ())
        if not scene or scene[-1] != anchor.last or scene[0] not in planner.x.confirmed:
            continue
        added = scene[:scene.index(anchor.first)]
        if not added or (seen | planner.redundant).intersection(added):
            continue
        for cue, group in planner.ending.setups:
            if (len(group) < 4 or cue not in planner.x.confirmed or cue not in seen
                    or not set(group) <= seen or group.index(cue) < 1):
                continue
            j = next((n for n, a in enumerate(anchors) if n > i and a.first == group[0]
                      and a.last == group[-1]), None)
            if j is None:
                continue
            source = next(s for s in sources if cue.startswith(s.episode.episode_id + ":"))
            for gap in _gaps(source, group, audit, deadline, frozen):
                start, stop = gap["entry"]["edge_ms"], gap["exit"]["edge_ms"]
                core = [k for k in group if start <= planner.lines[k][0] and planner.lines[k][1] <= stop]
                if (len(core) < 2 or cue not in core or locked.intersection(set(group) - set(core))
                        or not 4000 <= stop - start <= 22000):
                    continue
                proposed = list(anchors)
                proposed[i] = Anchor(first=scene[0], last=scene[-1])
                proposed[j] = Anchor(first=core[0], last=core[-1])
                compiled = compile_option(tuple(proposed), sources, plan.bundle_hash, policy, plan.candidate_id)
                if not compiled or len(compiled.render_map.segments) != len(anchors):
                    continue
                cuts = _cuts_from_plan(compiled, sources)
                axis = cuts[j].axis
                if axis.source.episode.asset.sha256 != gap["sha256"]:
                    continue
                cuts[j] = replace(cuts[j], start=axis.ms.index(start), end=axis.ms.index(stop))
                revised = _mapping(cuts, plan.candidate_id, plan.bundle_hash, compiled.story)
                revised.story.coverage(revised.render_map.segments)
                retained = _placed(planner, revised)
                before, after = planner.describe(plan), planner.describe(revised)
                if (not TARGET_MS <= revised.duration_ms <= MAX_MS - 1200 or planner.guard.assess(revised)[0]
                        or planner.x.report(revised)["missing"] or after["missing_required"]
                        or after["score"][:-1] != before["score"][:-1] or not after["ending"]["score"]
                        or not set(after["ending"]["review"]) <= retained
                        or seen - retained != set(group) - set(core) or not set(scene) <= retained):
                    continue
                audit[plan.candidate_id] = {
                    "operations": [{"kind": "complete_scene", "dialogue_ids": [*scene, *core],
                                    "added": list(added), "removed_or_partial": sorted(seen - retained)}],
                    "turn": gap, "before_ms": plan.duration_ms, "after_ms": revised.duration_ms,
                    "ending_scores": [before["ending"]["score"], after["ending"]["score"]],
                }
                return item.model_copy(update={"anchors": tuple(proposed), "plan": revised})
    return item


def balance(options, sources, policy, planner, narrative, audit, *, deadline=None, frozen=None):
    """Keep the previous candidate on any missing/conflicting evidence or unavailable local VAD."""
    if not planner or len(sources) < 4:
        return options
    result = [options[0]]
    for item in options[1:]:
        key = item.plan.candidate_id
        try:
            choice = _rebalance(item, planner, sources, policy, narrative.get(key, {}), audit,
                                deadline, frozen)
        except (OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError, MediaError,
                ImportError, AttributeError) as error:
            audit[key] = {"unavailable": type(error).__name__}
            choice = item
        result.append(choice)
    return tuple(result)


def aligned_for_review(item, sources, audit):
    """Refine token onsets only for the exact candidate whose two handles were verified."""
    handles = audit.get(item.plan.candidate_id, {}).get("handles")
    if handles:
        from auto_clip.enhanced.thread_edit import aligned

        return aligned(item, sources, handles)
    turn = audit.get(item.plan.candidate_id, {}).get("turn")
    if not turn:
        return sources
    edges = (turn["entry"], turn["exit"])
    if not any(p.source_hash == turn["sha256"] and p.source_start_ms == edges[0]["edge_ms"]
               and p.source_end_ms == edges[1]["edge_ms"] for p in item.plan.render_map.segments):
        return sources
    for index, source in enumerate(sources):
        if source.episode.asset.sha256 != turn["sha256"]:
            continue
        speech = source.transcript
        tokens = list(speech.words)
        for row in edges:
            low, high = row["quiet_ms"]
            onset = row["onset_ms"]
            if (not low + 96 <= row["edge_ms"] <= high - 128 or high - low < 288
                    or not 0 <= row["max_voice_probability"] <= .15 or onset != high - 32):
                return sources
            for n, w in enumerate(tokens):
                if (w.word_id == row["word_id"] and [w.start_ms, w.end_ms] == row["word_ms"]
                        and w.start_ms <= low < high <= w.end_ms - 64):
                    tokens[n] = w.model_copy(update={"start_ms": onset})
                    break
            else:
                return sources
        corrected = replace(source, transcript=speech.model_copy(update={"words": tuple(tokens)}))
        return (*sources[:index], corrected, *sources[index + 1:])
    return sources
