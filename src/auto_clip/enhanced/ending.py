"""Score an unresolved final exchange only with an earlier supported setup."""

import re
from itertools import combinations

from auto_clip.enhanced.exchanges import _groups
from auto_clip.enhanced.localization import _terms

# Group references to the same medium. These are topic hints, not claims about
# the identity of a person, the sender, or what the recording actually contains.
_AUDIO = re.compile(r"\b(?:voice (?:note|message|memo)|audio (?:message|file)|recording)\b",
                    re.IGNORECASE)
_PENDING = re.compile(
    r"\b(?:talk about|explain|tell me|show me|find out|what['’]s|who is|why did)\b", re.IGNORECASE,
)
_GENERIC = {"would", "want", "know", "about", "explain", "think", "right", "something", "going"}


def _topics(text):
    terms = {t for t in _terms(text) if len(t) >= 6} - _GENERIC
    if _AUDIO.search(text):
        terms.add("recorded_audio")
    return terms


class Ending:
    """Only consider the last natural speech exchange of the last usable episode."""

    def __init__(self, source, exchanges, blocks):
        self.tail, self.setups = (), ()
        self.repeated = False
        ep = source.episode.episode_id
        keys = exchanges.bounds.dialogue[ep]
        if not blocks or len(keys) < 3:
            return
        last = blocks[-1]
        lines = exchanges.lines
        if (last[-1] != keys[-1] or len(last) < 2 or last[0] not in exchanges.bounds.cuts
                or source.video_presentation.end_ms - lines[last[-1]][1] > 3000
                or lines[last[-1]][1] - lines[last[0]][0] > 25000
                or set(last) <= set(exchanges.intent.redundant)):
            return
        end_text = lines[last[-1]][2].strip()
        question = "?" in lines[last[-2]][2] and _PENDING.search(end_text)
        if not (question or end_text.endswith("?")):
            return
        topics = _topics(end_text)
        setups = []
        echoes = []
        for group in blocks[:-1]:
            if group[0] not in keys or len(group) < 2:
                continue
            for key in group:
                if key in exchanges.intent.redundant:
                    continue
                overlap = topics & _topics(lines[key][2])
                if "recorded_audio" in overlap or len(overlap) >= 2:
                    if key in exchanges.confirmed | exchanges.refs:
                        setups.append((key, group))
                        break
                    echoes.append((key, group, overlap))
        # With no corroborated cue in this episode, require the same topic
        # in two separate, independently cuttable earlier dialogue exchanges.
        if not setups and len(echoes) >= 2 and not exchanges.confirmed.intersection(keys):
            eligible = set(_groups(source, lines))
            for left, right in combinations(echoes, 2):
                a, b = left[1], right[1]
                shared = left[2] & right[2]
                if (a == b or not {a, b} <= eligible
                        or any(not exchanges.bounds.cuts[g[0]][2] for g in (a, b))
                        or "recorded_audio" not in shared and len(shared) < 2):
                    continue
                setups = [left[:2], right[:2]]
                self.repeated = True
                break
        if setups:
            self.tail = last
            self.setups = tuple(setups)

    def assess(self, seen, *, last_ref=None, runs=None):
        """Require the ending itself in a single run, never scattered across cuts."""
        if (not self.tail or last_ref != self.tail[-1] or not seen.issuperset(self.tail)
                or runs is not None and not runs[-1].issuperset(self.tail)):
            return 0, ()
        for index, (ref, group) in enumerate(self.setups):
            if ref not in seen:
                continue
            # Earlier speech and the final exchange may be in one continuous
            # shot. Count only setup lines retained together with the cue.
            retained = max((len(run.intersection(group)) for run in
                            (runs if runs is not None else [seen]) if ref in run), default=0)
            if retained < 2:
                continue
            # Prefer the original exchange over later references to it.
            priority = 2 if not self.repeated and index == 0 and retained == len(group) else 1
            return priority, (ref, self.tail[0], *self.tail[-2:])
        return 0, ()

    def describe(self, plan, exchanges, seen):
        if not self.tail:
            return {"score": 0, "reason": "no_supported_hook", "review": []}
        parts = plan.render_map.segments
        runs = [exchanges._placed([(p.episode_index, p.source_start_ms, p.source_end_ms)])
                for p in parts]
        last = self.tail[-1]
        at_end = last in runs[-1] and parts[-1].source_end_ms - exchanges.lines[last][1] <= 1500
        score, refs = self.assess(seen, last_ref=last if at_end else None, runs=runs)
        return {
            "score": score, "reason": "setup_and_hook" if score else "missing_setup_or_tail",
            **({"basis": "repeated_speech"} if self.repeated else {}),
            "setup_candidates": [r for r, _ in self.setups], "tail": list(self.tail),
            "review": list(dict.fromkeys(refs)),
        }
