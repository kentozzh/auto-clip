"""Global scene priorities for the opt-in edit, computed only from existing evidence."""

from dataclasses import dataclass
from itertools import combinations, pairwise, zip_longest

from auto_clip.editing.output_first import MAX_MS, TARGET_MS
from auto_clip.enhanced import states
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.decisions import compile_option
from auto_clip.enhanced.exchanges import _combine
from auto_clip.enhanced.identities import Identities


@dataclass(frozen=True)
class Priority:
    refs: tuple[str, ...]
    roles: tuple[str, ...]
    locked: frozenset[str]
    weight: int


def priorities(planner, sources):
    """Score a scene once per independent role. Long ASR runs do not earn extra votes."""
    roles = {
        "main": (8, planner.required | planner.guard.locked),
        "cause": (6, planner.continuity.ids),
        "conflict": (5, {k for t in planner.continuity.local if t.kind == "escalation" for k in t.refs}),
        "climax": (6, set(planner.intent.highlights)),
        "setup": (7, {cue for cue, _ in planner.ending.setups}),
        "hook": (9, set(planner.ending.tail)),
        "state": (4, {k for t in states.turns(planner, sources) for k in t.refs}),
        "confirmed": (2, planner.x.confirmed),
    }
    locks = planner.focus | planner.guard.locked | planner.continuity.ids | set(planner.ending.tail)
    locks.update(k for k in (planner.intent.opening, planner.intent.ending) if k)
    rows = []
    for group in planner.blocks:
        keys = frozenset(group)
        found = tuple(label for label, (_, ids) in roles.items() if keys.intersection(ids))
        weight = 1 + sum(roles[label][0] for label in found)
        rows.append(Priority(tuple(group), found, keys.intersection(locks), weight))
    return tuple(rows)


def distribute(floors, ceilings, weights, limit):
    """Give active scenes a weighted share, returning unused capacity to the rest."""
    if sum(floors) > limit or any(a > b for a, b in zip(floors, ceilings, strict=True)):
        return None
    targets = list(floors)
    left = limit - sum(targets)
    while left:
        active = [i for i, cap in enumerate(ceilings) if targets[i] < cap]
        if not active:
            break
        total = sum(weights[i] for i in active)
        available = left
        for i in sorted(active, key=lambda j: -weights[j]):
            share = max(1, available * weights[i] // total)
            take = min(left, ceilings[i] - targets[i], share)
            targets[i] += take
            left -= take
    return targets


def budget(planner, rows, item, limit_ms):
    """Charge full frame spans. A floor protects the entire interval between its cited lines."""
    spans = [(s.episode_index, s.source_start_ms, s.source_end_ms) for s in item.plan.render_map.segments]
    seen = planner.x._placed(spans)
    report = []
    for scene in rows:
        ids = scene.refs
        if not (scene.locked or set(ids) & seen or {"setup", "state"}.intersection(scene.roles)):
            continue
        cuts = planner.bounds.cuts
        if not all(k in cuts for k in ids):
            continue
        floor = [k for k in ids if k in scene.locked and k in seen]
        length = cuts[ids[-1]][1] - cuts[ids[0]][0]
        required = cuts[floor[-1]][1] - cuts[floor[0]][0] if floor else 0
        ep = planner.bounds.order[ids[0]]
        used = sum(max(0, min(b, cuts[ids[-1]][1]) - max(a, cuts[ids[0]][0]))
                   for n, a, b in spans if n == ep)
        report.append({"first": ids[0], "last": ids[-1], "roles": list(scene.roles),
                       "weight": scene.weight, "locked": sorted(scene.locked), "used_ms": used,
                       "minimum_ms": required, "full_ms": length})
    # Gaps inside existing continuous clips also consume real playback time.
    bridges = max(0, item.plan.duration_ms - sum(s["used_ms"] for s in report))
    targets = distribute([s["minimum_ms"] for s in report], [s["full_ms"] for s in report],
                         [s["weight"] for s in report], limit_ms - bridges)
    if targets is None:
        return None
    for row, target in zip(report, targets, strict=True):
        row["target_ms"] = target
    return {"scenes": report, "gaps_ms": bridges, "limit_ms": limit_ms}


@dataclass(frozen=True)
class Saving:
    index: int
    left: str
    right: str
    removed: tuple[str, ...]
    saved_ms: int


def savings(m, item, allocation, protected):
    """Propose only complete pauses or optional asides in long continuous takes."""
    cuts = m.bounds.cuts
    names = Identities(m).tracks(item.plan)
    locked = set(protected) | m.x.confirmed
    locked.update(p["id"] for track in names for p in track["mentions"])
    blocks = {k: block for block in m.blocks for k in block}
    targets = {s["first"]: s for s in allocation["scenes"]}
    needs_setup = any("setup" in s["roles"] and not s["used_ms"]
                      and s["target_ms"] < s["full_ms"] for s in targets.values())
    for index, (anchor, part) in enumerate(zip(item.anchors, item.plan.render_map.segments, strict=True)):
        if anchor.setup or part.source_end_ms - part.source_start_ms < 16000:
            continue
        keys = m.bounds.dialogue[part.episode_id]
        keys = keys[keys.index(anchor.first):keys.index(anchor.last) + 1]
        if set(keys).intersection(m.ending.tail):
            continue
        for i, left in enumerate(keys[:-1]):
            if not m.lines[left][2].strip().endswith((".", "!", "?")):
                continue
            for j in range(i + 1, min(len(keys), i + 10)):
                right = keys[j]
                removed = tuple(keys[i + 1:j])
                if locked.intersection(removed):
                    break
                if m.lines[left][2].strip().endswith("?") and (removed or blocks[left] == blocks[right]):
                    continue
                saved = cuts[right][0] - cuts[left][1]
                if not 2500 <= saved <= 13500 or not cuts[right][2]:
                    continue
                if (cuts[left][1] - part.source_start_ms < 3000
                        or (part.source_end_ms - cuts[right][0] < 3000 and right not in m.intent.highlights)):
                    continue
                if removed:
                    scene = targets.get(blocks[left][0])
                    # A short standalone line after a forceful reply can
                    # already be the other speaker's explanation. Do not keep
                    # its onset and cut straight to the next protected turn.
                    if (i and left not in locked and m.lines[left][1] - m.lines[left][0] < 1000
                            and m.lines[keys[i - 1]][2].rstrip().endswith(("!", "?"))
                            and m.lines[left][2].rstrip().endswith(".")):
                        continue
                    # Only shorten a low-information run between protected turns
                    # in the same scene. Never bridge a new question into its answer.
                    # An interruption can also be omitted as a whole when the
                    # next retained line is explicitly marked as the climax.
                    interrupted = (right in m.intent.highlights and len(removed) >= 2
                                   and m.lines[removed[0]][2].endswith("?")
                                   and m.lines[removed[-1]][2].endswith(("-", "—")))
                    if (not scene or blocks[left] != blocks[right] or not scene["locked"]
                            or (scene["used_ms"] <= scene["target_ms"] and not needs_setup)
                            or not (interrupted or m.lines[removed[-1]][2].rstrip().endswith((".", "!")))
                            or any(len(m.lines[k][2].split()) > 8 for k in removed)
                            or not locked.intersection(keys[:i + 1]) or right not in locked):
                        continue
                yield Saving(index, left, right, removed, saved)


def split(anchors, changes):
    """Apply disjoint savings together. Always name both sides of every new cut."""
    result = []
    for i, anchor in enumerate(anchors):
        first = anchor.first
        for edit in changes:
            if edit.index == i:
                result.append(Anchor(first=first, last=edit.left))
                first = edit.right
        result.append(anchor if first == anchor.first else Anchor(first=first, last=anchor.last))
    return tuple(result)


def _alternatives(m, item, before, protected):
    """Compare whole setups, supported final turns and complete character changes."""
    seen = m.x._placed([(s.episode_index, s.source_start_ms, s.source_end_ms)
                        for s in item.plan.render_map.segments])
    if before["ending"]["score"]:
        for cue, group in m.ending.setups:
            if cue not in m.x.confirmed:
                continue
            if cue in seen:
                if not set(group) <= seen:
                    yield "restore_setup", group, None
                continue
            suffix = group[group.index(cue):]
            for refs in dict.fromkeys((group, suffix)):
                if (len(refs) < 2 or not m.bounds.cuts[refs[0]][2]
                        or not set(refs[1:]).intersection(m.x.confirmed)
                        or seen.intersection(refs)):
                    continue
                yield "setup", refs, None
                # A later corroborated setup can carry both the unresolved
                # topic and the consequence. Never replace a complete exchange.
                if before["ending"]["score"] != 1 or m.ending.repeated:
                    continue
                for prior, old in m.ending.setups:
                    if prior not in seen or protected.intersection(old):
                        continue
                    for i, a in enumerate(item.anchors[1:-1], 1):
                        if a.first in old and a.last in old and not set(old) <= seen:
                            yield "alternate_setup", refs, i
    for turn in before["states"]:
        refs = tuple(turn["dialogue_ids"])
        if turn["missing"] and not seen.intersection(refs) and m.x.confirmed.intersection(refs):
            yield "state", refs, None


def _variations(m, item, demands, donors, slots):
    # Search is deliberately bounded independently of the compiler/render budget.
    for n in range(min(3, len(donors), max(0, slots - len(item.anchors))) + 1):
        for edits in combinations(donors, n):
            if any(a.index == b.index and m.lines[a.right][0] >= m.lines[b.left][0]
                   for a, b in pairwise(edits)):
                continue
            for kind, refs, exchange in demands:
                if exchange is not None and edits:
                    continue
                anchors = (item.anchors[:exchange] + item.anchors[exchange + 1:]
                           if exchange is not None else split(item.anchors, edits))
                added = Anchor(first=refs[0], last=refs[-1])
                proposal = _combine(m.bounds, anchors, added, slots)
                yield kind, refs, proposal
                if kind == "setup":
                    # If more time was freed than required, try restoring the
                    # earlier exchange at the same time as the later setup.
                    for recovery, group, _ in demands:
                        if recovery == "restore_setup":
                            restore = Anchor(first=group[0], last=group[-1])
                            yield "both_setups", (*group, *refs), _combine(m.bounds, proposal, restore, slots)


def _shortlist(m, item, demands, donors, slots, limit):
    """Give every distinct objective a chance before spending the compile budget."""
    groups, tested = {}, set()
    for kind, refs, proposal in _variations(m, item, demands, donors, slots):
        if proposal in tested or len(proposal) > slots or proposal == item.anchors:
            continue
        tested.add(proposal)
        estimate = m.bounds.estimate(proposal)
        if TARGET_MS <= estimate <= limit:
            groups.setdefault((kind, refs), []).append((kind, refs, proposal, estimate))
    for batch in zip_longest(*groups.values()):
        yield from filter(None, batch)


def _quality(m, rows, seen, ending, allocation):
    # Reward a second, independent setup and a confirmed follow-up turn.
    # A shortened partial cue does not earn credit for the complete scene.
    follow = sum(cue in seen and any(k in seen and k in m.x.confirmed for k in g[g.index(cue) + 1:])
                 for cue, g in m.ending.setups)
    cues = sum(cue in seen for cue, _ in m.ending.setups)
    by_key = {s["first"]: s for s in allocation["scenes"]}
    utility = 0
    for row in rows:
        scene = by_key.get(row.refs[0])
        if scene:
            kept = sum(m.lines[k][1] - m.lines[k][0] for k in row.refs if k in seen)
            utility += row.weight * min(kept, scene["target_ms"])
    return (ending, follow, cues, sum(set(t["dialogue_ids"]) <= seen for t in allocation["states"]),
            utility)


def ending_intact(m, previous, proposed):
    """Protect the exact final footage and a supported lead-in before considering gains."""
    old, new = previous.render_map.segments[-1], proposed.render_map.segments[-1]
    if (old.source_hash != new.source_hash or old.episode_id != new.episode_id
            or new.source_start_ms > old.source_start_ms or new.source_end_ms != old.source_end_ms):
        return False
    prior = m.describe(previous)["ending"]
    if not prior["score"]:
        return True
    after = m.describe(proposed)["ending"]
    if (after["score"] < prior["score"] or after["tail"] != prior["tail"]
            or not after["review"]):
        return False
    original, cue = prior["review"][0], after["review"][0]
    if cue == original:
        return True
    # Replace only a partial setup, with a later corroborated exchange about
    # the same pending topic. Require its follow-up in the same continuous run.
    if prior["score"] != 1 or m.ending.repeated or m.lines[cue][0] <= m.lines[original][0]:
        return False
    for key, group in m.ending.setups:
        if key == cue and cue in m.x.confirmed:
            suffix = group[group.index(cue):]
            return (len(suffix) > 1 and bool(set(suffix[1:]) & m.x.confirmed)
                    and any(set(suffix) <= m.x._placed([(s.episode_index, s.source_start_ms, s.source_end_ms)])
                            for s in proposed.render_map.segments[:-1]))
    return False


def search(m, sources, item, policy, generation, audit, *, compile_plan=compile_option, evidence=None):
    """Compare fully compiled alternatives to the current enhanced cut, never to an empty plan."""
    plan, anchors = item.plan, item.anchors
    key = plan.candidate_id
    if (item.origin != "enhanced" or not plan.story or len(anchors) != len(plan.render_map.segments)
            or any(a.setup or a.first not in m.lines or a.last not in m.lines for a in anchors)
            or len(m.blocks) > 64):
        return item
    before = m.describe(plan)
    if before["missing_required"] or m.x.report(plan)["missing"]:
        return item
    slots = policy.max_segments
    limit = min(MAX_MS, policy.hard_max_duration_ms) - max(1200, 250 * slots)
    rows = priorities(m, sources)
    table = budget(m, rows, item, limit)
    if not table:
        audit["reason"] = "protected_floor"
        return item

    def placed(p):
        return m.x._placed([(s.episode_index, s.source_start_ms, s.source_end_ms) for s in p.render_map.segments])

    seen = placed(plan)
    table["states"] = states.describe(tuple(states.turns(m, sources)), seen)
    locked = set().union(*(s.locked for s in rows))
    if evidence:
        locked.update(evidence.protect(seen))
    locked.update(k for t in table["states"] if not t["missing"] for k in t["dialogue_ids"])
    locked.update(k for stage in ("pacing", "narrative")
                  for op in generation.get(stage, {}).get(key, {}).get("operations", ())
                  for k in op["dialogue_ids"])
    arc = generation.get("arc", {}).get(key, {})
    locked.update(k for op in arc.get("operations", ()) for k in op["added"])
    demands = list(_alternatives(m, item, before | {"states": table["states"]}, locked))[:12]
    def quality(kept, ending):
        raw = _quality(m, rows, kept, ending, table)
        if not evidence:
            return raw
        return (raw[0], *evidence.score(kept), *raw[1:])

    current = quality(seen, before["ending"]["score"])
    audit.update(table, slots=slots, before=list(current), trials=[], reason="no_safe_gain")
    if not demands:
        return item
    donors = tuple(savings(m, item, table, locked))[:16]
    best, score = item, current
    for kind, refs, proposal, estimate in _shortlist(m, item, demands, donors, slots, limit):
        if len(audit["trials"]) >= 32:
            break
        trial = {"kind": kind, "refs": list(refs), "estimate_ms": estimate,
                 "anchors": [a.model_dump(mode="json") for a in proposal], "status": "rejected"}
        audit["trials"].append(trial)
        revised = compile_plan(proposal, sources, plan.bundle_hash, policy, key)
        if (not revised or len(revised.render_map.segments) != len(proposal)
                or not TARGET_MS <= revised.duration_ms <= limit or m.guard.assess(revised)[0]
                or m.x.report(revised)["missing"]):
            continue
        if not ending_intact(m, plan, revised):
            trial["status"] = "ending_protected"
            continue
        retained = placed(revised)
        after = m.describe(revised)
        if (not locked.intersection(seen) <= retained or not set(refs) <= retained
                or after["missing_required"] or any(a < b for a, b in zip(after["score"], before["score"], strict=True))):
            continue
        value = quality(retained, after["ending"]["score"])
        trial.update(status="valid", score=list(value), duration_ms=revised.duration_ms,
                     ending_before=before["ending"], ending_after=after["ending"],
                     added=sorted(retained - seen), removed=sorted(seen - retained))
        if value > score:
            best, score = item.model_copy(update={"plan": revised, "anchors": proposal}), value
            audit.update(reason=kind, winner=len(audit["trials"]) - 1, after=list(score),
                         operations=[{"kind": kind, "added": trial["added"], "dialogue_ids": trial["added"]}])
    return best


def _dynamic(m, sources, item, policy, generation, audit, evidence):
    """Explore bounded local alternatives. Equal semantic outcomes prefer fewer joins."""
    from auto_clip.enhanced.wide import compile_wide

    best = item
    results = []
    best_rank = None
    for slots in range(8, 13):
        record = {}
        wider = policy.model_copy(update={"max_segments": slots})
        try:
            choice = search(m, sources, item, wider, generation, record,
                            compile_plan=compile_option if slots == 8 else compile_wide, evidence=evidence)
        except (KeyError, ValueError, TypeError, IndexError, ArithmeticError) as exc:
            if slots == 8:
                raise
            results.append({"limit": slots, "reason": "unavailable", "error": type(exc).__name__})
            continue
        score = record.get("after", record.get("before"))
        if not score:
            if slots == 8:
                audit.update(record)
                return item
            results.append({"limit": slots, "reason": record.get("reason", "unavailable")})
            continue
        size = len(choice.plan.render_map.segments)
        # The last score (weighted milliseconds) depends on the frame reserve
        # for a given cap. Never spend extra cuts on that value alone.
        rank = (*score[:-1], -size)
        results.append({"limit": slots, "segments": size, "reason": record["reason"],
                        "compiled": len(record["trials"]), "score": score[:-1],
                        "duration_ms": choice.plan.duration_ms})
        if best_rank is None or rank > best_rank:
            best_rank, best = rank, choice
            audit.clear()
            audit.update(record)
    audit.update(alternatives=results, chosen_segments=len(best.plan.render_map.segments))
    return best


def allocate(options, sources, policy, planner, generation, *, compile_plan=compile_option,
             dynamic=False, evidence=None):
    """Preserve the base, candidate count and earlier plan when global analysis fails."""
    audit = generation.setdefault("allocation", {})
    result = [options[0]]
    for item in options[1:]:
        key = item.plan.candidate_id
        record = audit[key] = {}
        try:
            if dynamic and policy.max_segments == 8:
                revised = _dynamic(planner, sources, item, policy, generation, record, evidence)
            else:
                revised = search(planner, sources, item, policy, generation, record,
                                 compile_plan=compile_plan, evidence=evidence)
        except (KeyError, ValueError, TypeError, IndexError, ArithmeticError) as exc:
            audit[key] = {"unavailable": type(exc).__name__}
            revised = item
        if revised is not item:
            if key in generation.get("arc", {}):
                prior = generation["arc"].pop(key)
                record["superseded"] = prior
                visible = planner.x._placed([(p.episode_index, p.source_start_ms, p.source_end_ms)
                                             for p in revised.plan.render_map.segments])
                record["operations"].extend(
                    {"kind": "retained", "added": op["added"],
                     "dialogue_ids": [k for k in op["dialogue_ids"] if k in visible]}
                    for op in prior.get("operations", ())
                )
            record["previous_anchors"] = [a.model_dump(mode="json") for a in item.anchors]
        result.append(revised)
    return tuple(result)
