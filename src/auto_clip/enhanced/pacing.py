"""Recover nearby dramatic beats without trading away an already selected scene."""

from itertools import pairwise

from auto_clip.editing.output_first import MAX_MS
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.decisions import compile_option


def _edits(anchors, planner):
    """Only whole utterances. Do not take time from another scene to fill a pause."""
    lines = planner.lines
    bounds = planner.bounds
    last = anchors[-1]
    if planner.ending.tail and last.first == planner.ending.tail[0] and last.last == planner.ending.tail[-1]:
        previous = planner.blocks[-2] if len(planner.blocks) >= 2 else ()
        if (2 <= len(previous) <= 5 and bounds.order[previous[0]] == bounds.order[last.first]
                and not planner.redundant.intersection(previous)
                and 0 <= lines[last.first][0] - lines[previous[-1]][1] <= 5500
                and lines[last.first][0] - lines[previous[0]][0] <= 12000
                and bounds.cuts[previous[0]][2]
                and lines[previous[0]][0] - lines[anchors[-2].last][1] >= 3000
                and bounds.order[anchors[-2].last] == bounds.order[last.first]
                and any("?" in lines[k][2] for k in previous)
                and lines[previous[-1]][2].strip().endswith(("?", "!"))):
            yield "lead_in", (*anchors[:-1], Anchor(first=previous[0], last=last.last)), previous
    for i, (a, b) in enumerate(pairwise(anchors)):
        if bounds.order[a.last] != bounds.order[b.first]:
            continue
        ep = a.last.rsplit(":", 1)[0]
        order = bounds.dialogue[ep]
        middle = order[order.index(a.last) + 1:order.index(b.first)]
        gap = lines[b.first][0] - lines[a.last][1]
        if not middle and 0 < gap <= 2000:
            merged = Anchor(first=a.first, last=b.last)
            yield "continuous_scene", (*anchors[:i], merged, *anchors[i + 2:]), ()
        elif len(middle) == 1 and middle[0] not in planner.redundant:
            key = middle[0]
            start, end, text = lines[key]
            if (0 <= start - lines[a.last][1] <= 800 and 200 <= end - start <= 2400
                    and lines[b.first][0] - end >= 2500 and text.strip().endswith(("?", "!"))
                    and any(key in group and a.last in group for group in planner.blocks)):
                extended = Anchor(first=a.first, last=key)
                yield "finish_exchange", (*anchors[:i], extended, *anchors[i + 1:]), (key,)


def _contains(before, after):
    return all(any(
        a.source_hash == b.source_hash and a.episode_id == b.episode_id
        and b.source_start_ms <= a.source_start_ms and a.source_end_ms <= b.source_end_ms
        for b in after.render_map.segments
    ) for a in before.render_map.segments)


def _restore(candidate, sources, policy, planner):
    plan, anchors = candidate.plan, candidate.anchors
    if (candidate.origin != "enhanced" or not plan.story or len(anchors) < 2
            or len(anchors) != len(plan.render_map.segments)
            or any(a.setup or a.first not in planner.lines or a.last not in planner.lines
                   for a in anchors)):
        return candidate, []
    changes = []
    # Re-evaluate adjacency after each operation. Leave room for cut alignment.
    for _ in range(3):
        for kind, proposal, added in _edits(anchors, planner):
            if planner.bounds.estimate(proposal) > MAX_MS - 1500:
                continue
            edited = compile_option(proposal, sources, plan.bundle_hash, policy, plan.candidate_id)
            if (not edited or not _contains(plan, edited) or planner.guard.assess(edited)[0]
                    or planner.describe(edited)["score"] < planner.describe(plan)["score"]):
                continue
            changes.append({"kind": kind, "added_ms": edited.duration_ms - plan.duration_ms,
                            "dialogue_ids": list(added)})
            anchors, plan = proposal, edited
            break
        else:
            break
    if not changes:
        return candidate, []
    return candidate.model_copy(update={"plan": plan, "anchors": anchors}), changes


def pace(options, sources, policy, planner, audit):
    """Polish in place within candidate slots, before collecting physical cut signals."""
    if not planner:
        return options
    result = [options[0]]
    for item in options[1:]:
        try:
            revised, changes = _restore(item, sources, policy, planner)
        except (KeyError, IndexError, ValueError, TypeError):
            revised, changes = item, []
        if changes and not any(
            revised.plan.render_map == alt.plan.render_map for alt in options if item is not alt
        ) and not any(revised.plan.render_map == alt.plan.render_map for alt in result):
            audit[item.plan.candidate_id] = {
                "original": item.plan.model_dump(mode="json"), "operations": changes,
            }
            result.append(revised)
        else:
            result.append(item)
    return tuple(result)


def restored_ids(decision, audit):
    """A verified adjacent repair retains the original candidate's story contract."""
    if not decision.changed_segments:
        return set()
    winner = decision.selected
    key = winner.plan.candidate_id
    if winner.origin == "repair":
        key = key.removesuffix("-fix")
    operations = audit.get(key, {}).get("operations", ())
    return {k for op in operations for k in op["dialogue_ids"]}


def review_restored(decision, audit):
    """Review all added dialogue in the finished movie, including interior lines."""
    extra = restored_ids(decision, audit)
    if not extra:
        return decision
    return decision.model_copy(update={"review_ids": tuple(sorted(extra.union(decision.review_ids)))})
