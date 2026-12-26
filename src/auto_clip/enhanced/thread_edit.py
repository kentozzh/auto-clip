"""Reconnect a missing instruction and decision to a later consequence."""

from dataclasses import replace
from itertools import groupby, pairwise, product

from auto_clip.editing.output_first import MAX_MS, TARGET_MS
from auto_clip.enhanced.arc import _probabilities, _turns
from auto_clip.enhanced.audio_samples import _pcm
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.narrative import _placed
from auto_clip.enhanced.states import _change, turns
from auto_clip.enhanced.wide import compile_wide
from auto_clip.media.timeline import MediaError, fraction


def _valleys(source, stop, deadline):
    """Keep only low speech runs between two actual speech onsets."""
    if not deadline or stop > 300000:
        return []
    pcm = _pcm(source.episode.asset.path, fraction(source.timeline.common_origin), stop, deadline)
    if pcm is None:
        return []
    try:
        levels = _probabilities(pcm, deadline)
    except MediaError:
        raise
    except Exception:  # noqa: BLE001 - optional local ONNX providers expose distinct errors.
        return []
    result = []
    for quiet, it in groupby(range(len(levels)), lambda j: 0 <= levels[j] <= .15):
        if not quiet:
            continue
        indices = list(it)
        lo, hi = indices[0], indices[-1] + 1
        if (hi - lo >= 8 and any(p >= .75 for p in levels[max(lo - 14, 0):lo])
                and any(p >= .75 for p in levels[hi:hi + 14])):
            result.append([lo * 32, hi * 32, round(max(levels[lo:hi]), 6)])
    return result


def _handle(source, word, valleys, index, side, *, between=False):
    """Choose a real frame with quiet on both sides. An ASR onset may include a pause."""
    ticks = source.frame_axis.ms
    for a, b, prob in valleys:
        if not 0 <= prob <= .15:
            continue
        if between:
            if not a < word.start_ms <= b or b - a < 256:
                continue
            low, high = a + 80, min(word.start_ms - 80, b - 96)
        else:
            if (len(word.raw_text.strip()) > 8 or not 600 <= word.end_ms - word.start_ms <= 4000
                    or not word.start_ms <= a < b <= word.end_ms - 32 or b - a < 288
                    or word.end_ms - b > 600):
                continue
            low, high = a + 128, b - 144
        choices = [t for t in ticks if low <= t <= high]
        if not choices:
            continue
        at = choices[-1] if side == "entry" else choices[0]
        if between and any(w.start_ms < at < w.end_ms for w in source.transcript.words):
            continue
        return {"sha256": source.episode.asset.sha256, "index": index, "side": side, "edge_ms": at,
                "quiet_ms": [a, b], "max_voice_probability": prob, "between": between,
                "word_id": word.word_id, "word_ms": [word.start_ms, word.end_ms],
                "onset_ms": word.start_ms if between else b - 32}


def aligned(item, sources, handles):
    """Revalidate all overrides together, without altering the shared transcript."""
    parts = item.plan.render_map.segments
    for i, src in enumerate(sources):
        if not src.transcript or src.episode.asset.sha256 != handles[0]["sha256"]:
            continue
        words = {w.word_id: w for w in src.transcript.words}
        for h in handles:
            idx = h["index"]
            word = words.get(h["word_id"])
            if (not word or not 0 <= idx < len(parts) or h["side"] not in ("entry", "exit")
                    or parts[idx].episode_id != src.episode.episode_id
                    or parts[idx].source_hash != h["sha256"]):
                return sources
            at = parts[idx].source_start_ms if h["side"] == "entry" else parts[idx].source_end_ms
            valley = [*h["quiet_ms"], h["max_voice_probability"]]
            if (at != h["edge_ms"] or h != _handle(src, word, [valley], idx, h["side"], between=h["between"])):
                return sources
            if not h["between"]:
                words[word.word_id] = word.model_copy(update={"start_ms": h["onset_ms"]})
        speech = src.transcript.model_copy(update={"words": tuple(words.values())})
        return (*sources[:i], replace(src, transcript=speech), *sources[i + 1:])
    return sources


def _merge(m, anchors, stakes):
    """Join a short instruction to its consequences. Keep the full risk and cost."""
    for j, (a, b) in enumerate(pairwise(anchors)):
        if not (b.first == stakes[0] and b.last == stakes[-1]
                and 0 <= m.lines[b.first][0] - m.lines[a.last][1] <= 4000
                and m.bounds.order[a.last] == m.bounds.order[b.first]):
            continue
        for link in m.continuity.local:
            if link.kind != "instruction_reply" or link.refs[-1] != a.last:
                continue
            start = link.refs[0]
            if m.lines[start][0] < m.lines[a.first][0]:
                continue
            for seq in (stakes, stakes[:-1]):
                change = _change([m.lines[k][2].strip() for k in seq])
                if change and change[0] == "stakes":
                    yield (*anchors[:j], Anchor(first=start, last=seq[-1]), *anchors[j + 2:]), seq


def _requests(m, seen, evidence, changes):
    """Demand both independently grounded cause/effect links and the state reversal."""
    for callback in evidence.links:
        if callback["kind"] != "recording_callback":
            continue
        cue, topic, order, consequence, final = callback["refs"]
        if (not {cue, consequence, final} <= seen or seen.intersection((topic, order))
                or not any(t["kind"] == "order_and_lock" and t["refs"] == [order, consequence]
                           for t in evidence.links)):
            continue
        for turn in changes:
            if (turn.kind != "reversal" or m.bounds.order[order] != m.bounds.order[turn.refs[0]]
                    or seen.intersection(turn.refs) or m.redundant.intersection((topic, order, *turn.refs))
                    or not 0 <= m.lines[turn.refs[0]][0] - m.lines[order][1] <= 6000
                    or not 0 <= m.lines[consequence][0] - m.lines[turn.refs[-1]][1] <= 24000):
                continue
            yield cue, topic, order, consequence, turn.refs


def _handles(src, m, rows, cue, topic, index, valleys):
    prev, setup = rows[index - 1:index + 1]
    group = next((g for k, g in m.ending.setups if k == cue), ())
    if (not group or (setup.first, setup.last) != (group[0], group[-1])
            or prev.first == prev.last or prev.first not in m.bridges.values()
            or m.bounds.order[prev.first] != m.bounds.order[cue]):
        return
    episode = src.episode.episode_id

    def ref(w):
        return f"{episode}:{w.utterance_id}"

    tokens = src.transcript.words
    # A fresh sentence after the rhetorical question introduces the callback.
    entries = [w for p, w in pairwise(tokens) if ref(w) == ref(p) == topic
               and p.raw_text.endswith(("?", ".", "!")) and w.start_ms - p.end_ms >= 240]
    exits = [w for w in tokens if ref(w) == prev.last and w.raw_text.casefold() in
             ("don't", "don't.", "but", "wait", "stop", "no", "never")]
    for first, last in _turns(src, group):
        starts = [first, *(w for w in tokens if ref(w) == ref(first)
                           and w.start_ms > first.start_ms and w.raw_text.casefold() in ("i'm", "i", "we're"))]
        for exit_word, start_word, entry_word in product(exits[:3], starts[:3], entries[:3]):
            edges = [_handle(src, exit_word, valleys, index - 1, "exit"),
                     _handle(src, start_word, valleys, index, "entry"),
                     _handle(src, last, valleys, index, "exit"),
                     _handle(src, entry_word, valleys, index + 1, "entry", between=True)]
            if not all(edges):
                continue
            a, b = edges[1]["edge_ms"], edges[2]["edge_ms"]
            core = [k for k in group if a <= m.lines[k][0] and m.lines[k][1] <= b]
            if cue in core and len(core) >= 2:
                yield edges, Anchor(first=core[0], last=core[-1])


def _restore(item, m, sources, policy, generation, evidence, changes, deadline, frozen, report):
    plan = item.plan
    name = plan.candidate_id
    previous = generation.get("state_edit", {}).get(name, {})
    if (item.origin != "enhanced" or previous.get("reason") != "stakes" or not plan.story
            or len(item.anchors) != len(plan.render_map.segments)
            or any(a.setup for a in item.anchors) or len(m.blocks) > 64):
        return item
    seen = _placed(m, plan)
    before = m.describe(plan)
    requests = list(_requests(m, seen, evidence, changes))
    if not requests or before["missing_required"] or m.x.report(plan)["missing"]:
        return item
    report.update(reason="insufficient_evidence", compiled=0)
    locked = m.focus | m.x.refs | m.x.confirmed | m.continuity.ids | m.guard.locked | evidence.protect(seen)
    locked.update(k for stage in ("narrative", "arc", "pacing", "allocation")
                  for op in generation.get(stage, {}).get(name, {}).get("operations", ())
                  for k in op["dialogue_ids"])
    slots = 12 if policy.max_segments == 8 else policy.max_segments
    wider = policy.model_copy(update={"max_segments": slots})
    cap = min(MAX_MS, policy.hard_max_duration_ms) - max(2000, 300 * len(item.anchors))
    for cue, topic, order, consequence, reversal in requests[:2]:
        src = next(s for s in sources if topic.startswith(s.episode.episode_id + ":"))
        digest = src.episode.asset.sha256
        if frozen is None:
            valleys = _valleys(src, m.lines[topic][1] + 800, deadline)
        else:
            audit = frozen.get(name, {})
            valleys = audit.get("valleys", []) if audit.get("sha256") == digest else []
        report.update(valleys=valleys, sha256=digest)
        if not valleys:
            continue
        for t in changes:
            if t.kind != "stakes" or not seen.issuperset(t.refs):
                continue
            for rows, kept in _merge(m, item.anchors, t.refs):
                i = len(rows) - 2
                if i < 1 or rows[-1].first not in m.ending.tail or len(rows) + 1 > slots:
                    continue
                for edges, core in _handles(src, m, rows, cue, topic, i, valleys):
                    if report["compiled"] >= 16:
                        return item
                    report.update(reason="no_safe_recovery", compiled=report["compiled"] + 1)
                    lead = rows[i - 1].first
                    proposal = (*rows[:i - 1], Anchor(first=lead, last=lead), core,
                                Anchor(first=order, last=reversal[-1]), rows[-1])
                    revised = compile_wide(proposal, sources, plan.bundle_hash, wider, name,
                                           handles={(h["index"], h["side"]): h for h in edges})
                    if not revised or not TARGET_MS <= revised.duration_ms <= cap:
                        continue
                    candidate = item.model_copy(update={"plan": revised, "anchors": proposal})
                    if (aligned(candidate, sources, edges) is sources or m.guard.assess(revised)[0]
                            or m.x.report(revised)["missing"]):
                        continue
                    after = m.describe(revised)
                    placed = _placed(m, revised)
                    removed = seen - placed
                    if (removed & locked or after["missing_required"] or not after["ending"]["score"]
                            or not placed.issuperset(before["ending"]["review"])
                            or after["score"][:-1] != before["score"][:-1]
                            or placed - seen != {order, *reversal} or not placed.issuperset(kept)
                            or not evidence.score(placed) > evidence.score(seen)):
                        continue
                    report.update(reason="order_and_reversal", before_ms=plan.duration_ms,
                                  after_ms=revised.duration_ms, removed_or_partial=sorted(removed),
                                  partial_callback=topic, handles=edges,
                                  ending_scores=[before["ending"]["score"], after["ending"]["score"]],
                                  operations=[{"kind": "state_reversal", "added": [order, *reversal],
                                               "dialogue_ids": [order, *reversal, rows[-1].first, consequence]}])
                    return candidate
    return item


def reconnect(options, sources, policy, planner, generation, evidence, *, deadline=None, frozen=None):
    if not planner or not evidence or len(sources) < 2:
        return options
    log = generation.setdefault("threads", {})
    result = [options[0]]
    changes = tuple(turns(planner, sources))
    for item in options[1:]:
        name = item.plan.candidate_id
        record = log[name] = {}
        try:
            candidate = _restore(item, planner, sources, policy, generation, evidence, changes,
                                 deadline, frozen, record)
        except MediaError as exc:
            if exc.code in ("input_invalid", "source_identity_changed"):
                raise
            record.update(reason=exc.code)
            candidate = item
        except (KeyError, ValueError, TypeError, OSError, IndexError, RuntimeError, ImportError, ArithmeticError) as exc:
            record.update(reason=type(exc).__name__)
            candidate = item
        if candidate is not item:
            generation["arc"].setdefault(name, {})["handles"] = record["handles"]
            old = generation["state_edit"][name]
            removed = set(record["removed_or_partial"])
            old["prior_operations"] = old["operations"]
            old["operations"] = [
                op | {field: [r for r in op[field] if r not in removed] for field in ("added", "dialogue_ids")}
                for op in old["prior_operations"]
            ]
        result.append(candidate)
    return tuple(result)
