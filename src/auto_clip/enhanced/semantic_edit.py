"""Reconnect a truncated address to its reply using whole, corroborated dialogue."""

import re
from itertools import combinations

from auto_clip.editing.output_first import MAX_MS, TARGET_MS
from auto_clip.enhanced.allocation import split
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.narrative import _placed
from auto_clip.enhanced.state_edit import _pauses
from auto_clip.enhanced.wide import compile_wide

_ADDRESS = re.compile(r"^(?:(?:Mr|Mrs|Ms|Dr)\.? )?[A-Z][a-z]{1,20}(?: [A-Z][a-z]{1,20})?,\s+(?:I|you|when|if|we)\b")


def openings(m, anchors, seen):
    """Require a named lead-in, complete following turn, and an actual cross-episode response."""
    for link in m.continuity.local:
        if link.kind != "cross_episode_reply" or not seen.issuperset(link.refs):
            continue
        for i, anchor in enumerate(anchors[:-1]):
            if anchor.last != link.refs[0] or anchors[i + 1].first != link.refs[1]:
                continue
            block = next((b for b in m.blocks if anchor.first in b and b[-1] == anchor.last), ())
            if not block or block[0] not in m.x.confirmed or not m.bounds.cuts[block[0]][2]:
                continue
            missing = block[:block.index(anchor.first)]
            if not 1 <= len(missing) <= 3 or (seen | m.redundant).intersection(missing):
                continue
            first, last = m.lines[missing[0]], m.lines[missing[-1]]
            if (not _ADDRESS.match(first[2].strip()) or last[1] - first[0] > 12000
                    or not last[2].strip().endswith((".", "!", "?"))
                    or not 0 <= m.lines[anchor.first][0] - last[1] <= 3000):
                continue
            yield i, missing, link.refs


def _restore(m, item, sources, policy, log):
    plan = item.plan
    if (item.origin != "enhanced" or not plan.story or len(m.blocks) > 64
            or len(item.anchors) != len(plan.render_map.segments)
            or any(a.setup or a.first not in m.lines or a.last not in m.lines for a in item.anchors)):
        return item
    seen = _placed(m, plan)
    before = m.describe(plan)
    if before["missing_required"] or m.x.report(plan)["missing"]:
        return item
    slots = 12 if policy.max_segments == 8 else policy.max_segments
    wide = policy.model_copy(update={"max_segments": slots})
    best = None
    proposals = {}
    for pos, missing, link in openings(m, item.anchors, seen):
        anchors = list(item.anchors)
        anchors[pos] = Anchor(first=missing[0], last=anchors[pos].last)
        pauses = [p for p in _pauses(m, anchors) if p.index != pos][:12]
        for count in range(min(3, slots - len(anchors)) + 1):
            for combo in combinations(pauses, count):
                if len({p.index for p in combo}) != count:
                    continue
                rows = split(anchors, combo)
                cap = min(MAX_MS, policy.hard_max_duration_ms) - max(2000, 300 * len(rows))
                estimate = m.bounds.estimate(rows)
                if TARGET_MS <= estimate <= cap:
                    proposals[rows] = (count, -estimate, missing, link, combo, cap)
    if not proposals:
        return item
    log.update(reason="no_safe_gain", compiled=0)
    for rows, (_, _, missing, link, combo, cap) in sorted(
        proposals.items(), key=lambda p: p[1][:2]
    )[:20]:
        log["compiled"] += 1
        updated = compile_wide(rows, sources, plan.bundle_hash, wide, plan.candidate_id)
        if (not updated or not TARGET_MS <= updated.duration_ms <= cap or m.guard.assess(updated)[0]
                or m.x.report(updated)["missing"] or _placed(m, updated) != seen.union(missing)):
            continue
        after = m.describe(updated)
        if after["missing_required"] or any(a < b for a, b in zip(after["score"], before["score"], strict=True)):
            continue
        log.update(reason="restore_address", before_ms=plan.duration_ms, after_ms=updated.duration_ms,
                   pauses=[{"left": p.left, "right": p.right, "ms": p.saved_ms} for p in combo],
                   operations=[{"kind": "address_reply", "added": list(missing),
                                "dialogue_ids": [*missing, *link]}])
        best = item.model_copy(update={"plan": updated, "anchors": rows})
        break
    return best or item


def restore(options, sources, policy, planner, generation):
    if not planner:
        return options
    records = generation.setdefault("semantic_edit", {})
    result = [options[0]]
    for item in options[1:]:
        key = item.plan.candidate_id
        record = records[key] = {}
        arc = generation.get("arc", {}).get(key, {})
        if arc.get("turn") or arc.get("handles"):
            result.append(item)
            continue
        try:
            result.append(_restore(planner, item, sources, policy, record))
        except (KeyError, ValueError, IndexError, TypeError, ArithmeticError) as error:
            record["unavailable"] = type(error).__name__
            result.append(item)
    return tuple(result)
