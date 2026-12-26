"""Resolve explicit names in trustworthy dialogue. A mention is not a speaker label."""

import re
from collections import defaultdict

_NAME = r"[A-Z][a-z]{2,}(?:-[A-Z][a-z]+)?"
_SELF = re.compile(rf"\b(?:I['’]m|I am|[Mm]y name is) ({_NAME}) ({_NAME})\b")
_RELATIVE = re.compile(rf"\b({_NAME}) ({_NAME}), (?:her|his|my|their) (?:ex|boss|father|mother|brother|sister)\b")
_TITLE = re.compile(rf"\b((?:[Mm]r|[Mm]s|[Mm]rs|[Dd]r)\.?) ({_NAME})\b")
_ADDRESS = re.compile(rf"^(?:Aunt |Uncle )?({_NAME})(?:,|\?$)")
_DISCUSS = re.compile(rf"(?:\b(?:[Ll]ook into|[Ii]nvestigate|[Cc]heck on) |^)({_NAME})(?:['’]s\b| finally\b|\.(?!\.))")
_SKIP = {"Sorry", "Boss", "Wait", "Hey", "Yes", "Look", "Sir", "Please", "What", "Why", "Well",
         "Stop", "Fine", "Okay", "You", "Now", "How", "Mom", "Dad", "There", "Thanks", "Who"}


def _resolve(lines):
    full, titles = defaultdict(set), defaultdict(set)
    raw = []
    for key, (_, _, text) in lines.items():
        for pattern, role in ((_SELF, "self"), (_RELATIVE, "relationship")):
            for match in pattern.finditer(text):
                first, last = match.groups()
                if first in _SKIP or last in _SKIP:
                    continue
                full[first].add(first + " " + last)
                full[last].add(first + " " + last)
                raw.append((key, first + " " + last, role))
        for match in _TITLE.finditer(text):
            title, surname = match.groups()
            title = title.rstrip(".").title()
            titles[surname].add(title)
            raw.append((key, surname, "title"))
        for pattern, role in ((_ADDRESS, "address"), (_DISCUSS, "reference")):
            match = pattern.search(text.strip())
            if match and match[1] not in _SKIP:
                raw.append((key, match[1], role))
    for key, value, role in raw:
        if len(full[value]) > 1 or len(titles[value]) > 1:
            continue
        name = next(iter(full[value]), value)
        if role == "title" and not full[value]:
            name = next(iter(titles[value])) + ". " + value
        yield key, name, role


class Identities:
    """Name continuity is scored once per character, regardless of repeated dialogue."""

    def __init__(self, planner, confirmed=()):
        self.by_name = defaultdict(dict)
        blocks = {k: n for n, block in enumerate(planner.blocks) for k in block}
        for key, name, role in _resolve(planner.lines):
            if key in blocks:
                self.by_name[name][key] = {
                    "id": key, "scene": blocks[key], "role": role, "episode": key.rsplit(":", 1)[0],
                }
        self.x = planner.x
        # An optional line still needs a clean onset when the final plan keeps it.
        self.timed = self.x.confirmed.union(confirmed)

    def tracks(self, plan):
        placed = self.x._placed([(s.episode_index, s.source_start_ms, s.source_end_ms)
                                 for s in plan.render_map.segments])
        tracks = []
        for name, occurrences in self.by_name.items():
            rows = [row for key, row in occurrences.items() if key in placed]
            if len({r["scene"] for r in rows}) < 2:
                continue
            roles = {r["role"] for r in rows}
            # A bare name repeated in reports might denote a place or an object.
            if not (roles.intersection({"self", "relationship", "title"}) or {"address", "reference"} <= roles):
                continue
            tracks.append({"name": name, "mentions": rows,
                           "cross_episode": len({r["episode"] for r in rows}) > 1})
        return tracks

    def address_entries(self, plan):
        """A caption can confirm the line, but ASR supplies the address, never the caption."""
        addresses = {k for rows in self.by_name.values() for k, r in rows.items()
                     if r["role"] == "address" and k in self.timed}
        entries = []
        for s in plan.render_map.segments[1:]:
            for key in sorted(addresses):
                start, end, _ = self.x.lines[key]
                if (self.x.bounds.order[key] == s.episode_index and end <= s.source_end_ms
                        and 0 <= start - s.source_start_ms <= 100 and end - start >= 3000):
                    entries.append(key)
        return entries


def continuity(decision, index, audit):
    if not index or not decision.changed_segments:
        return decision
    tracks = index.tracks(decision.selected.plan)
    audit["tracks"] = tracks
    audit["address_entries"] = index.address_entries(decision.selected.plan)
    evidence = set(decision.review_ids)
    for track in tracks:
        refs = track["mentions"]
        evidence.update((refs[0]["id"], refs[-1]["id"]))
    return decision.model_copy(update={"review_ids": tuple(sorted(evidence))})
