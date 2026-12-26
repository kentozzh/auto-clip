"""Ground optional narrative suggestions in the existing, ordered edit evidence."""

import re
from itertools import pairwise

from pydantic import ValidationError

from auto_clip.editing.output_first import _planning_evidence
from auto_clip.enhanced.contracts import Candidate, Intent, Link, Proposal
from auto_clip.enhanced.subtitles import words


def _result(text):
    """Conservative positive evidence. A request, hypothesis or lack of result cannot qualify."""
    return (
        "?" not in text
        and not re.search(
            r"\b(?:no|not|never|if|maybe|yet|whether|could|would|might|when|without)\b|n't\b",
            text, re.IGNORECASE,
        )
        and re.search(
            r"\b(?:found|identified|confirmed|proved|confess(?:ed|es)|admitted|"
            r"caught|solved|revealed|reveals|discovered|resolved|verdict)\b", text, re.IGNORECASE,
        )
    )


def parse_intent(raw: dict, sources: tuple, *, audit=None) -> Intent:
    """Ignore an invalid member without invalidating a different usable suggestion."""
    if not isinstance(raw, dict):
        return Intent()
    position, text, can_start = {}, {}, {}
    for src in sources:
        episode = _planning_evidence(src)
        for key, (_, _, valid) in episode["cut_bounds"].items():
            can_start[key] = valid
        for key, start, _, line in episode["dialogue"]:
            position[key] = (src.episode.episode_index, start)
            text[key] = line
        for item in (*episode["observations"], *episode["scene_context"]):
            if key := item.get("evidence_id"):
                position[key] = (src.episode.episode_index, item["start_ms"])
                text[key] = item["description"]

    def items(name):
        values = raw.get(name)
        return values if isinstance(values, (tuple, list)) else ()

    def valid(key):
        return isinstance(key, str) and key in position and key in can_start

    def record(name, kept, limit):
        if audit is None:
            return
        received = len(items(name))
        audit[name] = {
            "received": received, "kept": kept, "discarded": received - kept,
            "over_limit": max(0, received - limit),
            "invalid_type": name in raw and not isinstance(raw[name], (tuple, list)),
        }

    def refs(name, blocked=()):
        kept = tuple(dict.fromkeys(k for k in items(name) if valid(k) and k not in blocked))[:32]
        record(name, len(kept), 32)
        return kept

    links, candidates = [], []
    for item in items("links"):
        try:
            link = Link.model_validate(item)
        except ValidationError:
            continue
        if (valid(link.cause) and valid(link.effect) and link not in links
                and position[link.cause] < position[link.effect]):
            links.append(link)
            if len(links) == 12:
                break

    def eligible(part):
        keys = (part.first, part.last, part.setup or part.last)
        if not all(valid(key) for key in keys):
            return False
        first, last, setup = (position[key] for key in keys)
        return (
            first[0] == last[0] == setup[0] and first <= last and can_start[part.first]
            and (setup >= first or can_start[part.setup])
        )

    for item in items("candidates"):
        try:
            proposal = Proposal.model_validate(item)
        except ValidationError:
            continue
        if not all(eligible(part) for part in proposal.segments):
            continue
        sequence = [position[p.first] for p in proposal.segments]
        if sequence == sorted(sequence) and sequence[0][0] != sequence[-1][0]:
            if proposal not in candidates:
                candidates.append(proposal)
            if len(candidates) == 2:
                break

    opening, ending = raw.get("opening"), raw.get("ending")
    if not valid(opening) or not can_start[opening]:
        opening = None
    if not valid(ending) or (opening and position[ending] <= position[opening]):
        ending = None
    state = raw.get("state")
    if state not in ("introduced", "escalating", "investigating", "revealed", "resolved"):
        state = "unknown"
    if state in ("revealed", "resolved") and (
        not ending or not _result(text[ending]) or not any(l.effect == ending for l in links)
    ):
        state = "unknown"
    required, highlights = refs("required"), refs("highlights")
    protected = {opening, ending, *required, *highlights}
    protected.update(k for link in links for k in (link.cause, link.effect))
    conflict = raw.get("conflict")
    record("links", len(links), 12)
    record("candidates", len(candidates), 2)
    if audit is not None:
        audit["rejected_scalars"] = [
            name for name, checked in (("opening", opening), ("ending", ending), ("state", state))
            if name in raw and raw[name] != checked
        ]
        if "conflict" in raw and (not isinstance(conflict, str) or len(conflict) > 512):
            audit["rejected_scalars"].append("conflict")
    return Intent(
        conflict=conflict[:512] if isinstance(conflict, str) and (required or links) else "",
        state=state, links=tuple(links), required=required, highlights=highlights,
        redundant=refs("redundant", protected),
        opening=opening, ending=ending, candidates=tuple(candidates),
    )


_DIRECTIVE = re.compile(
    r"\?|\b(?:tell me|find out|show me|look into|come here|right now|immediately|explain)\b", re.IGNORECASE
)
_RESPONSE = re.compile(
    r"\b(?:I can explain|I didn't|I don't know|I will|I'm sorry|misunderstanding|"
    r"let me explain|of course|don't worry|yes|no)\b", re.IGNORECASE,
)


def local_intent(sources, baseline: Candidate) -> Intent:
    """Suggest only local English exchange completions and verbatim cross-episode recaps.

    These hints cannot invalidate a baseline. Avoid inferring speaker identity, solutions,
    or semantic links from two neighbouring images.
    """
    speech = {s.episode.episode_id: _planning_evidence(s)["dialogue"] for s in sources}
    parts = baseline.plan.render_map.segments
    links, redundant = [], []

    def included(part):
        return [line for line in speech[part.episode_id]
                if part.source_start_ms <= line[1] and line[2] <= part.source_end_ms]

    for part in parts:
        heard = included(part)
        if not heard or part.source_end_ms - heard[-1][2] > 1000:
            continue
        key, _, end, prompt = heard[-1]
        replies = [r for r in speech[part.episode_id] if end <= r[1] < end + 1500]
        if not replies:
            continue
        reply = replies[0]
        answer = _DIRECTIVE.search(prompt) and _RESPONSE.search(reply[3])
        objection = (
            re.search(r"\byou(?:'re)?\b", prompt, re.IGNORECASE) and reply[3].strip().endswith("!")
            and len(words(reply[3])) <= 4 and len(replies) > 1
            and re.match(r"(?:don't|stop|how dare|leave)\b", replies[1][3], re.IGNORECASE)
        )
        if answer or objection:
            links.append(Link(cause=key, effect=reply[0]))

    for left, right in pairwise(parts):
        if right.episode_index != left.episode_index + 1:
            continue
        tail = included(left)
        if not tail or left.source_end_ms - tail[-1][2] > 1000:
            continue
        phrase = " ".join(" ".join(words(line[3])) for line in tail
                          if line[2] >= left.source_end_ms - 20000)
        for key, start, _, line in included(right):
            if start <= 12000 and len(words(line)) >= 5 and (
                " " + " ".join(words(line)) + " " in " " + phrase + " "
            ):
                redundant.append(key)

        if not _DIRECTIVE.search(tail[-1][3]) or right.source_start_ms > 18000:
            continue
        responses = [r for r in speech[right.episode_id]
                     if r[1] <= 12000 and r[2] >= right.source_start_ms - 6000
                     and r[2] <= right.source_end_ms and r[0] not in redundant
                     and len(words(r[3])) >= 3 and _RESPONSE.search(r[3])]
        if len(responses) == 1:
            links.append(Link(cause=tail[-1][0], effect=responses[0][0]))
    return Intent(links=tuple(dict.fromkeys(links))[:12], redundant=tuple(dict.fromkeys(redundant))[:32])
