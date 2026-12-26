"""Restore a missing state change before probing cuts. Keep the base immutable."""

from dataclasses import replace
from itertools import combinations, pairwise

from auto_clip.editing.output_first import MAX_MS, TARGET_MS, _cuts_from_plan
from auto_clip.enhanced.allocation import Saving, split
from auto_clip.enhanced.arc import aligned_for_review
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.narrative import _placed
from auto_clip.enhanced.states import turns
from auto_clip.enhanced.wide import compile_wide, mapping


def _requests(m, item, seen, changes, evidence):
    """Only reconnect state to a retained premise and consequence in its own episode."""
    pressure = {r["refs"][0] for r in evidence.states["facts"] if r["state"] == "keep_working"}
    for change in changes:
        refs = change.refs
        if (seen | m.redundant).intersection(refs) or not m.bounds.cuts[refs[0]][2]:
            continue
        ep = m.bounds.order[refs[0]]
        start, end = m.lines[refs[0]][0], m.lines[refs[-1]][1]
        for i, (left, right) in enumerate(pairwise(item.anchors)):
            a, b = left.last, right.first
            if (ep != m.bounds.order[a] or ep != m.bounds.order[b]
                    or not 0 <= start - m.lines[a][1] <= 6000 or not 0 <= m.lines[b][0] - end <= 20000):
                continue
            if change.kind == "reversal":
                if a not in pressure or a not in m.x.confirmed or not set(m.ending.tail).intersection(seen):
                    continue
            elif (not m.x.confirmed.intersection(refs)
                  or not any(t.kind == "escalation" and seen.issuperset(t.refs)
                             and m.bounds.order[t.refs[0]] == ep and 0 <= m.lines[t.refs[0]][0] - end < 15000
                             for t in m.continuity.local)):
                continue
            yield i, change, (a, *refs, b)


def _pauses(m, anchors):
    """Do not shorten a word, a question/answer pair, or the ending."""
    for i, anchor in enumerate(anchors):
        ids = m.bounds.dialogue[anchor.first.rsplit(":", 1)[0]]
        rows = ids[ids.index(anchor.first):ids.index(anchor.last) + 1]
        if set(rows).intersection(m.ending.tail):
            continue
        for a, b in pairwise(rows):
            gap = m.bounds.cuts[b][0] - m.bounds.cuts[a][1]
            text = m.lines[a][2].strip()
            restart = (gap >= 5000 and any(block[0] == b for block in m.blocks)
                       and text[-1:].isalnum() and m.lines[b][2].lower().startswith(("you ", "i ", "we ")))
            if (2800 <= gap <= 7500 and m.bounds.cuts[b][2]
                    and m.lines[a][1] - m.lines[a][0] >= 400
                    and (text.endswith((".", "!")) or restart)
                    and m.bounds.cuts[a][1] - m.bounds.cuts[anchor.first][0] >= 2800
                    and m.bounds.cuts[anchor.last][1] - m.bounds.cuts[b][0] >= 3000):
                yield Saving(i, a, b, (), gap)


def _variants(m, anchors, at, change, limit):
    """Compare a new run with an extension. Spend up to three extra cuts on pauses."""
    first, last = change.refs[0], change.refs[-1]
    for attach in (False, True):
        proposed = list(anchors)
        if attach:
            proposed[at] = Anchor(first=anchors[at].first, last=last)
        else:
            proposed.insert(at + 1, Anchor(first=first, last=last))
        if len(proposed) > limit:
            continue
        pauses = tuple(_pauses(m, proposed))[:12]
        for count in range(min(limit - len(proposed), 3) + 1):
            for combo in combinations(pauses, count):
                if len({p.index for p in combo}) == count:
                    yield split(proposed, combo), combo


def _condense(m, rows, candidate, seen, locked):
    """Previously verified VAD handles can shorten dialogue around a repeated setup."""
    yield rows, None, None, set()
    for gap in candidate:
        group = tuple(gap["scene"])
        start, end = gap["entry"]["edge_ms"], gap["exit"]["edge_ms"]
        core = tuple(k for k in group if start <= m.lines[k][0] and m.lines[k][1] <= end)
        removed = set(group) - set(core)
        if (not 4000 <= end - start <= 22000 or len(core) < 2 or not seen.issuperset(group)
                or not removed or removed.intersection(locked)
                or not any(ref in core and tuple(ids) == group for ref, ids in m.ending.setups)
                or not any(ref in seen and ref not in group for ref, _ in m.ending.setups)):
            continue
        for j, a in enumerate(rows):
            if (a.first, a.last) == (group[0], group[-1]):
                replacement = Anchor(first=core[0], last=core[-1])
                yield (*rows[:j], replacement, *rows[j + 1:]), gap, j, removed


def _compile(m, sources, policy, item, rows, turn, pos):
    plan = compile_wide(rows, sources, item.plan.bundle_hash, policy, item.plan.candidate_id)
    if not plan or not turn:
        return plan
    cuts = _cuts_from_plan(plan, sources)
    segment = cuts[pos]
    axis = segment.axis
    if axis.source.episode.asset.sha256 != turn["sha256"]:
        return None
    start, end = (axis.ms.index(turn[k]["edge_ms"]) for k in ("entry", "exit"))
    if (axis.ms[start] > m.lines[rows[pos].first][0]
            or axis.ms[end] < m.lines[rows[pos].last][1]):
        return None
    cuts[pos] = replace(segment, start=start, end=end)
    revised = mapping(cuts, plan.candidate_id, plan.bundle_hash, plan.story)
    revised.story.coverage(revised.render_map.segments)
    audit = {plan.candidate_id: {"turn": turn}}
    probe = item.model_copy(update={"plan": revised})
    return revised if aligned_for_review(probe, sources, audit) is not sources else None


def _restore(item, m, sources, policy, evidence, changes, generation, record):
    plan = item.plan
    key = plan.candidate_id
    if (item.origin != "enhanced" or not plan.story or len(item.anchors) != len(plan.render_map.segments)
            or any(a.setup or a.first not in m.lines or a.last not in m.lines for a in item.anchors)
            or generation["arc"].get(key, {}).get("turn") or len(m.blocks) > 64):
        return item
    before = m.describe(plan)
    if before["missing_required"] or m.x.report(plan)["missing"]:
        return item
    seen = _placed(m, plan)
    locked = m.focus | m.x.refs | m.x.confirmed | m.guard.locked | m.continuity.ids | evidence.protect(seen)
    locked.update(k for t in changes for k in t.refs)
    locked.update(k for stage in ("pacing", "narrative", "arc")
                  for op in generation[stage].get(key, {}).get("operations", ()) for k in op["dialogue_ids"])
    limit = 12 if policy.max_segments == 8 else policy.max_segments
    wider = policy.model_copy(update={"max_segments": limit})
    candidates = {}
    gaps = generation["arc"].get("gaps", ())
    for i, change, required in _requests(m, item, seen, changes, evidence):
        for proposal, pauses in _variants(m, item.anchors, i, change, limit):
            for rows, turn, pos, removed in _condense(m, proposal, gaps, seen, locked):
                estimate = m.bounds.estimate(rows)
                if turn:
                    estimate += (turn["exit"]["edge_ms"] - turn["entry"]["edge_ms"]
                                 - m.bounds.estimate((rows[pos],)))
                cap = min(MAX_MS, policy.hard_max_duration_ms) - max(2000, len(rows) * 300)
                if not TARGET_MS <= estimate <= cap:
                    continue
                rank = (len(removed), len(rows), sum(p.saved_ms for p in pauses), -estimate)
                candidates[rows] = (rank, turn, pos, removed, required, change, pauses, cap)
    record.update(reason="no_safe_recovery", feasible=len(candidates), compiled=0)
    for rows, (_, turn, pos, removed, required, change, pauses, cap) in sorted(
        candidates.items(), key=lambda pair: pair[1][0]
    )[:24]:
        record["compiled"] += 1
        try:
            revised = _compile(m, sources, wider, item, rows, turn, pos)
        except ValueError:
            continue
        if (not revised or not TARGET_MS <= revised.duration_ms <= cap or m.guard.assess(revised)[0]
                or m.x.report(revised)["missing"]):
            continue
        kept = _placed(m, revised)
        after = m.describe(revised)
        if (seen - kept != removed or not kept.issuperset(required) or after["missing_required"]
                or (kept - seen) != set(change.refs) or after["score"][:-1] != before["score"][:-1]
                or not kept.issuperset(before["ending"]["review"])
                or (after["ending"]["score"] < before["ending"]["score"]
                    and not (turn and after["ending"]["score"] and change.kind == "reversal"))):
            continue
        record.update(reason=change.kind, before_ms=plan.duration_ms, after_ms=revised.duration_ms,
                      segments=len(rows), removed_or_partial=sorted(removed),
                      ending_scores=[before["ending"]["score"], after["ending"]["score"]],
                      pauses=[{"left": p.left, "right": p.right, "ms": p.saved_ms} for p in pauses],
                      operations=[{"kind": "state_" + change.kind, "added": list(change.refs),
                                   "dialogue_ids": list(required)}])
        if turn:
            record["turn"] = turn
        return item.model_copy(update={"plan": revised, "anchors": rows})
    return item


def restore(options, sources, policy, planner, generation, evidence):
    if not planner or not evidence:
        return options
    audit = generation.setdefault("state_edit", {})
    result = [options[0]]
    changes = tuple(turns(planner, sources))
    for item in options[1:]:
        key = item.plan.candidate_id
        record = audit[key] = {}
        try:
            choice = _restore(item, planner, sources, policy, evidence, changes, generation, record)
        except (KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
            audit[key] = {"unavailable": type(exc).__name__}
            choice = item
        if choice is not item:
            if "turn" in record:
                generation["arc"][key] = {"turn": record["turn"], "operations": []}
                removed = set(record["removed_or_partial"])
                allocation = generation["allocation"].setdefault(key, {})
                allocation["prior_operations"] = allocation.get("operations", [])
                allocation["operations"] = [
                    op | {field: [k for k in op[field] if k not in removed] for field in ("added", "dialogue_ids")}
                    for op in allocation["prior_operations"]
                ]
            result.append(choice)
        else:
            result.append(item)
    return tuple(result)
