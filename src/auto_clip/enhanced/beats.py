"""Choose pause targets from ordered dramatic events in the winning edit."""

import itertools

from auto_clip.enhanced import peaks
from auto_clip.enhanced.continuity import _RISK

ADDRESS_LEAD_MS = 480
ADDRESS_RELEASE_MS = 160


def _beat(kind, target, refs):
    return {"beat": kind, "target_ms": target, "dialogue_ids": list(dict.fromkeys(refs))}


def targets(planner, plan, narrative, tracks=(), groups=(), addresses=()):
    """Score actual segment edges. Never create a cut inside a continuous exchange."""
    record = narrative.get(plan.candidate_id.removesuffix("-fix"), {})
    segments = plan.render_map.segments
    runs = []
    for part in segments:
        refs = planner.x._placed([(part.episode_index, part.source_start_ms, part.source_end_ms)])
        runs.append(sorted(refs, key=lambda k: (planner.lines[k][0], planner.lines[k][1], k)))
    seen = set().union(*runs)
    exchanges = [t for t in planner.continuity.local if seen.issuperset(t.refs)]
    turns = [t["dialogue_ids"] for t in record.get("states", ()) if seen.issuperset(t["dialogue_ids"])]
    hook = planner.describe(plan)["ending"]
    result = {}
    elapsed = set()
    for i, (left, right) in enumerate(itertools.pairwise(runs)):
        elapsed.update(left)
        if not left or not right:
            continue
        a, b = left[-1], right[0]
        reply = next((t for t in exchanges if t.kind in ("cross_episode_reply", "instruction_reply")
                      and (a, b) in zip(t.refs, t.refs[1:])), None)
        peak = next((t for t in exchanges if t.kind == "escalation" and elapsed.issuperset(t.refs)
                     and planner.bounds.order[t.refs[-1]] == planner.bounds.order[a]
                     and 0 <= planner.lines[a][1] - planner.lines[t.refs[-1]][1] <= 30000), None)
        turn = next((refs for refs in turns if refs[-1] == a or refs[0] == b), None)
        # Let a repeated address play as a continuation, but do not connect
        # two scenes because they both mention an absent third person.
        address = next(((src, dst) for t in tracks
                        for dst in t["mentions"] if dst["id"] in right[:2] and dst["role"] in ("address", "title")
                        for src in t["mentions"] if src["id"] in left and src["scene"] != dst["scene"]
                        and src["role"] in ("self", "address", "title")), None)
        if b in addresses:
            # The lead may contain the first syllable. Keep a separate short
            # release for the previous line, plus room for one source frame.
            result[i] = _beat("address_entry", ADDRESS_LEAD_MS + ADDRESS_RELEASE_MS + 40, (b,))
        elif reply:
            result[i] = _beat("direct_reply", 160, (a, b))
        elif peak and _RISK.search(planner.lines[a][2]):
            result[i] = _beat("threat_release", 440, (*peak.refs, a, b))
        elif turn:
            if turn[0] == b:
                result[i] = _beat("reaction", 340, (a, *turn))
            elif planner.lines[a][2].rstrip().endswith("?"):
                result[i] = _beat("interruption", 160, (a, b))
            else:
                result[i] = _beat("after_decision", 400, (*turn, b))
        elif (i == len(runs) - 2 and hook["score"] and planner.ending.tail
              and set(planner.ending.tail).issubset(right)):
            result[i] = _beat("ending_setup", 360, (a, b, right[-1]))
        elif any(op["kind"] == "command_reply" and op["added"][0] == b
                 for op in record.get("operations", ())):
            result[i] = _beat("follow_through", 180, (a, b))
        elif address:
            src, dst = address
            result[i] = _beat("named_return", 180, (src["id"], dst["id"]))
    peaks.adjust(result, runs, groups)
    return result
