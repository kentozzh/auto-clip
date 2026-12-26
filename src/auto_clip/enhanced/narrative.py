"""Repair supported omissions between scenes, within existing enhanced candidate slots."""

import re
from dataclasses import dataclass
from itertools import pairwise

from auto_clip.editing.output_first import MAX_MS, TARGET_MS
from auto_clip.enhanced import states
from auto_clip.enhanced.continuity import _COMMAND
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.decisions import compile_option
from auto_clip.enhanced.story import _RESPONSE
from auto_clip.enhanced.subtitles import words

_CONNECTIVE = re.compile(
    r"^(?:most of all|more importantly|above all|what['’]s more|and then|which is why|"
    r"that['’]s why|even worse|on top of that)\b", re.IGNORECASE,
)
_LIMIT = MAX_MS - 1200
_ORDER = re.compile(r"^(?:tell me|find out|show me|look into|come here|explain)\b", re.IGNORECASE)
_APOLOGY = re.compile(
    r"(?:(?P<first>[a-z]+) )?(?:i (?:m|am) )?(?:so |really )?sorry"
    r"(?: (?P<last>[a-z]+))?(?: i didn t mean to)?"
)


def _address(text):
    """Only a complete, repeated apology. Any extra facts disqualify it."""
    match = _APOLOGY.fullmatch(" ".join(words(text)))
    if match and bool(match["first"]) != bool(match["last"]):
        return match["first"] or match["last"]
    return None


@dataclass(frozen=True)
class Bridge:
    kind: str
    at: int
    refs: tuple
    evidence: tuple
    extend: bool = False


def _placed(planner, plan):
    return planner.x._placed([(s.episode_index, s.source_start_ms, s.source_end_ms)
                              for s in plan.render_map.segments])


def _command_scene(texts):
    """Only a complete directive and reply, with context for 'them' or 'the others'."""
    if not 2 <= len(texts) <= 4:
        return False
    order, reply = texts[-2:]
    return bool((_ORDER.match(order) or _COMMAND.match(order))
                and order.endswith((".", "!")) and _RESPONSE.match(reply) and reply.endswith((".", "!"))
                and not _CONNECTIVE.match(texts[0])
                and (len(texts) > 2 or not re.search(r"\b(them|others|it)\b", order, re.IGNORECASE)))


def _semantics(planner, anchors):
    lines, bounds = planner.lines, planner.bounds
    for i, (_, right) in enumerate(pairwise(anchors), 1):
        key = right.first
        block = next((g for g in planner.blocks if key in g), ())
        if not block or not _CONNECTIVE.match(lines[key][2].strip()):
            continue
        pos = block.index(key)
        if not pos or lines[key][0] - lines[block[pos - 1]][1] > 2500:
            continue
        # Include the full antecedent, never just the last chunk of an ASR sentence.
        start = pos - 1
        while start and not lines[block[start - 1]][2].rstrip().endswith((".", "!", "?")):
            start -= 1
        refs = block[start:pos]
        if (lines[key][0] - lines[refs[0]][0] <= 10000 and bounds.cuts[refs[0]][2]
                and not _CONNECTIVE.match(lines[refs[0]][2].strip())):
            yield Bridge("antecedent", i, refs, (*refs, key), True)

    for i, (left, right) in enumerate(pairwise(anchors), 1):
        a, b = left.last, right.first
        if bounds.order[a] != bounds.order[b]:
            continue
        order = bounds.dialogue[a.rsplit(":", 1)[0]]
        refs = order[order.index(a) + 1:order.index(b)]
        if (not refs or tuple(refs) not in planner.blocks or not bounds.cuts[refs[0]][2]
                or lines[refs[-1]][1] - lines[refs[0]][0] > 12000
                or lines[refs[0]][0] - lines[a][1] > 6000 or lines[b][0] - lines[refs[-1]][1] > 12000):
            continue
        if (_command_scene([lines[k][2].strip() for k in refs])
                and 0 <= lines[refs[-1]][0] - lines[refs[-2]][1] <= 2000):
            yield Bridge("command_reply", i, tuple(refs), (a, *refs))


def _bridges(planner, anchors, turns=(), semantics=True):
    if semantics:
        yield from _semantics(planner, anchors)
    # A state scene must connect both retained neighbours in the same episode.
    # Never transplant an "I" monologue to fill a gap elsewhere.
    lines, bounds = planner.lines, planner.bounds
    for i, (left, right) in enumerate(pairwise(anchors), 1):
        a, b = left.last, right.first
        if bounds.order[a] != bounds.order[b]:
            continue
        order = bounds.dialogue[a.rsplit(":", 1)[0]]
        gap = tuple(order[order.index(a) + 1:order.index(b)])
        for change in turns:
            if (change.refs == gap and bounds.cuts[gap[0]][2]
                    and 0 <= lines[gap[0]][0] - lines[a][1] <= 6000
                    and 0 <= lines[b][0] - lines[gap[-1]][1] <= 10000):
                yield Bridge("state_" + change.kind, i, gap, (a, *gap, b))


def _variants(planner, anchors, bridge, locked, sources=()):
    new = list(anchors)
    if bridge.extend:
        new[bridge.at] = Anchor(first=bridge.refs[0], last=new[bridge.at].last)
    else:
        new.insert(bridge.at, Anchor(first=bridge.refs[0], last=bridge.refs[-1]))
    yield tuple(new), ()
    if not bridge.extend or planner.bounds.estimate(new) <= _LIMIT:
        return
    # A repeated aside can fund a missing premise. Keep the scene, all marked
    # speech and the question/answer structure. Never borrow from the bookends.
    for i in range(1, bridge.at):
        a = anchors[i]
        order = planner.bounds.dialogue[a.first.rsplit(":", 1)[0]]
        keys = order[order.index(a.first):order.index(a.last) + 1]
        if len(keys) < 4 or locked.intersection(keys[-2:]):
            continue
        head, echo, repeat = (planner.lines[k][2].strip() for k in keys[-3:])
        address = _address(echo)
        if (not address or address != _address(repeat)
                or not all(t.endswith((".", "!")) for t in (head, echo, repeat))
                or "?" in echo + repeat
                or planner.lines[keys[-3]][1] - planner.lines[a.first][0] < 3000):
            continue
        speakers = {u.speaker_id for s in sources if s.transcript for u in s.transcript.utterances
                    if f"{s.episode.episode_id}:{u.utterance_id}" in keys[-2:]}
        if len(speakers) > 1:
            continue
        yield (*new[:i], Anchor(first=a.first, last=keys[-3]), *new[i + 1:]), tuple(keys[-2:])


def _apply(item, sources, policy, planner, protected, record, turns, semantics):
    anchors, plan = item.anchors, item.plan
    if (item.origin != "enhanced" or not plan.story or len(anchors) < 2
            or len(anchors) != len(plan.render_map.segments)
            or any(a.setup or a.first not in planner.lines or a.last not in planner.lines
                   for a in anchors)):
        return item
    locked = (planner.focus | planner.x.refs | planner.x.confirmed | planner.continuity.ids
              | planner.guard.locked | protected)
    locked.update(k for t in turns for k in t.refs)
    for _ in range(3):
        seen = _placed(planner, plan)
        for bridge in _bridges(planner, anchors, turns, semantics):
            if (seen | planner.redundant).intersection(bridge.refs):
                continue
            reason = "budget"
            for proposal, removed in _variants(planner, anchors, bridge, locked, sources):
                if len(proposal) > policy.max_segments or planner.bounds.estimate(proposal) > _LIMIT:
                    continue
                edited = compile_option(proposal, sources, plan.bundle_hash, policy, plan.candidate_id)
                reason = "protection"
                if (not edited or not min(TARGET_MS, plan.duration_ms) <= edited.duration_ms <= _LIMIT
                        or len(edited.render_map.segments) != len(proposal)
                        or planner.guard.assess(edited)[0]):
                    continue
                retained = _placed(planner, edited)
                if (seen - retained != set(removed) or not retained.issuperset(bridge.evidence)
                        or planner.x.report(edited)["missing"] or any(
                            x < y for x, y in zip(planner.describe(edited)["score"],
                                                  planner.describe(plan)["score"], strict=True)
                        )):
                    continue
                record["operations"].append({
                    "kind": bridge.kind, "dialogue_ids": list(bridge.evidence),
                    "added": list(bridge.refs), "removed": list(removed),
                    "delta_ms": edited.duration_ms - plan.duration_ms,
                })
                locked.update(bridge.evidence)
                anchors, plan = proposal, edited
                break
            else:
                entry = {"kind": bridge.kind, "missing": list(bridge.refs), "reason": reason}
                if entry not in record["unresolved"]:
                    record["unresolved"].append(entry)
                continue
            break
        else:
            break
    return item.model_copy(update={"anchors": anchors, "plan": plan})


def narrate(options, sources, policy, planner, audit, pacing, *, semantics=True, character=True):
    if not planner:
        return options
    result = [options[0]]
    turns = tuple(states.turns(planner, sources)) if character else ()
    for item in options[1:]:
        key = item.plan.candidate_id
        record = {"operations": [], "unresolved": []}
        protected = {k for op in pacing.get(key, {}).get("operations", ()) for k in op["dialogue_ids"]}
        try:
            revised = _apply(item, sources, policy, planner, protected, record, turns, semantics)
        except (ValueError, KeyError, IndexError, TypeError) as error:
            revised, record = item, {"status": type(error).__name__}
        if revised != item and any(revised.plan.render_map == o.plan.render_map for o in (*result, *options)):
            revised, record = item, {"status": "duplicate"}
        if turns:
            record["states"] = states.describe(turns, _placed(planner, revised.plan))
        audit[key] = record
        result.append(revised)
    return tuple(result)
