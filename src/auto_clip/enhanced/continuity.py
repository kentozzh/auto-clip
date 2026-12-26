"""Cited links and conservative dialogue dependencies, never inferred action labels."""

import re
from dataclasses import dataclass
from itertools import pairwise

from auto_clip.enhanced.localization import _terms
from auto_clip.enhanced.story import _DIRECTIVE, _RESPONSE
from auto_clip.enhanced.subtitles import words

_INQUIRY = re.compile(r"\b(?:look into|investigate|find out about|check on)\s+([a-z]{3,})\b", re.IGNORECASE)
_REPORT = re.compile(r"\b(?:I['’]ve got it|I found out|here['’]s the report|we found out)\b", re.IGNORECASE)
_RISK = re.compile(r"\b(?:kill|die|threat|worth something|or else|regret|pay for)\b", re.IGNORECASE)
_COMMAND = re.compile(r"\b(?:find me|bring me|call me|send me|go get|take him|take her)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Thread:
    kind: str
    refs: tuple[str, ...]


def _escalation(refs, x, nearby=None):
    for i, (a, b) in enumerate(pairwise(refs)):
        if (not _RISK.search(x.lines[a][2]) or not _RISK.search(x.lines[b][2])
                or not 0 <= x.lines[b][0] - x.lines[a][1] <= 3000):
            continue
        for key in refs[:i]:
            if "?" not in x.lines[key][2] or x.lines[b][1] - x.lines[key][0] > 22000:
                continue
            if nearby is not None:
                # No frame corroboration. Require two distinct terms, one
                # each from the demand and threat, in nearby mandatory lines.
                demand = nearby & _terms(x.lines[key][2])
                threat = nearby & _terms(x.lines[a][2])
                if not demand or not threat or len(demand | threat) < 2:
                    continue
            elif b not in x.confirmed:
                continue
            yield Thread("escalation", (key, a, b))
            break


def dialogue_threads(x, blocks=()):
    """Identify only auditable ordering constraints on the source speech clock."""
    for response in x.replies:
        if response.bridge:
            yield Thread("cross_episode_reply", (response.bridge, *response.refs))
        else:
            yield Thread("instruction_reply", response.refs)
    for keys in x.bounds.dialogue.values():
        for first, last in pairwise(keys):
            _, b, text = x.lines[first]
            a, _, reply = x.lines[last]
            if (0 <= a - b <= 2000 and (_DIRECTIVE.search(text) or _COMMAND.search(text))
                    and _RESPONSE.search(reply)
                    and {first, last}.intersection(x.refs)
                    and not {first, last}.intersection(x.intent.redundant)):
                yield Thread("instruction_reply", (first, last))
        for i, key in enumerate(keys):
            match = _INQUIRY.search(x.lines[key][2])
            if not match or key not in x.refs | x.confirmed:
                continue
            topic = match[1].casefold()
            if topic in {"the", "this", "that", "them", "him", "her", "someone", "everything"}:
                continue
            results = []
            for j in range(i + 1, len(keys)):
                opening = keys[j]
                if x.lines[opening][0] - x.lines[key][1] > 90000:
                    break
                if not _REPORT.search(x.lines[opening][2]):
                    continue
                report = [k for k in keys[j:j + 6] if x.lines[k][1] - x.lines[opening][0] <= 15000]
                proof = next((k for k in report[1:] if k in x.confirmed
                              and topic in words(x.lines[k][2])), None)
                if proof:
                    results.append((opening, proof))
            if len(results) == 1:
                yield Thread("inquiry_report", (key, *results[0]))
    # Preserve the complete escalation between a demand, a threat and a reply.
    for item in x.items:
        yield from _escalation(item.refs, x)
    for refs in blocks:
        ep = refs[0].rsplit(":", 1)[0]
        keys = x.bounds.dialogue[ep]
        if len(refs) < 3 or x.confirmed.intersection(keys):
            continue
        start, end = x.lines[refs[0]][0], x.lines[refs[-1]][1]
        nearby = set()
        for ref in set(keys).intersection(x.intent.required).difference(refs):
            a, b, text = x.lines[ref]
            if start - 15000 <= a and b <= end + 15000:
                nearby.update(_terms(text))
        if len(nearby) >= 2:
            yield from _escalation(refs, x, nearby)


class Continuity:
    def __init__(self, exchanges, blocks=()):
        self.model = tuple(Thread("cited", (l.cause, l.effect)) for l in exchanges.intent.links
                           if l.cause in exchanges.lines and l.effect in exchanges.lines)
        self.local = tuple(dict.fromkeys(dialogue_threads(exchanges, blocks)))
        self.ids = {k for t in self.model + self.local for k in t.refs}

    def score(self, seen):
        # A bare report without its request is not a completed investigation.
        return (
            sum(all(k in seen for k in t.refs) for t in self.model),
            sum(all(k in seen for k in t.refs) for t in self.local),
            -sum(t.refs[-1] in seen and not all(k in seen for k in t.refs[:-1])
                 for t in self.model + self.local),
        )

    def report(self, seen):
        return [
            {"kind": t.kind, "refs": list(t.refs),
             "missing": [k for k in t.refs if k not in seen]}
            for t in self.model + self.local
        ]
