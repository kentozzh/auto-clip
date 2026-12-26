"""Conservative evidence for enhanced-only editing, in source speech time."""

import re
from collections import defaultdict

from auto_clip.enhanced.characters import Cast, affirmed, timeline


def dependencies(planner, cast, states):
    """Follow a repeated topic across scenes only when its antecedent is unique."""
    scenes = {k: n for n, block in enumerate(planner.blocks) for k in block}
    by_state = defaultdict(list)
    for row in states["facts"]:
        by_state[row["state"]].append(row["refs"][0])
    result = []

    def earlier(key, state):
        return [ref for ref in by_state[state] if planner.bounds.order[key] == planner.bounds.order[ref]
                and scenes[ref] < scenes[key] and 0 <= planner.lines[key][0] - planner.lines[ref][1] <= 120000]

    def add(kind, refs, subject=None):
        if (len({scenes[k] for k in refs}) > 1 and not set(refs).intersection(planner.redundant)
                and planner.x.confirmed.intersection(refs)):
            result.append({"kind": kind, "refs": list(refs), "subject": subject})

    for thread in planner.continuity.local:
        if thread.kind != "inquiry_report":
            continue
        request, _, report = thread.refs
        subjects = [name for name, hits in cast.mentions.items() if request in hits and report in hits]
        if len(subjects) == 1 and request in by_state["investigation_requested"]:
            add("named_report", thread.refs, subjects[0])

    for locked in by_state["trapped"]:
        causes = earlier(locked, "keep_working")
        if len(causes) != 1 or not {locked, *causes} <= planner.x.confirmed:
            continue
        order = causes[0]
        add("order_and_lock", (order, locked))
        for end in by_state["confront"]:
            if locked not in earlier(end, "trapped") and scenes[locked] != scenes[end]:
                continue
            if (planner.bounds.order[locked] != planner.bounds.order[end]
                    or not 0 <= planner.lines[end][0] - planner.lines[locked][1] <= 30000):
                continue
            # An explicit callback is needed in the scene imposing the restriction.
            topics = [k for k in planner.blocks[scenes[order]] if k in planner.x.confirmed
                      and 0 <= planner.lines[order][0] - planner.lines[k][1] <= 3000
                      and re.search(r"\bbecause of the (voice note|message|recording)\b", planner.lines[k][2], re.IGNORECASE)]
            if len(topics) != 1:
                continue
            topic = topics[0]
            causes = earlier(topic, "accident")
            # A generic message might not be the recording played at the end.
            if (len(causes) == 1 and causes[0] in planner.x.confirmed
                    and all(re.search(r"\b(?:voice (?:note|memo|message)|recording)\b", planner.lines[k][2], re.IGNORECASE)
                            for k in (causes[0], topic, end))):
                add("recording_callback", (causes[0], topic, order, locked, end))
    return result


def audit_links(links, seen):
    return [row | {"missing": [k for k in row["refs"] if k not in seen],
                   "unexplained": row["refs"][-1] in seen and not seen.issuperset(row["refs"])}
            for row in links]


# Semantics must agree on both channels. Additional actions in the same
# description (e.g. grabbing someone during a report on debt) get no timestamp.
_EVENTS = (
    ("threat_response", r"\b(?:pushes|threatens|fights back)\b", r"\b(?:kill|hurt|stop) you\b"),
    ("lock", r"\blocked\b", r"\b(?:door|gate).{0,12}\blocked\b"),
    ("restriction", r"\b(?:before .{1,12}leave|cannot leave|not leaving)\b", r"\b(?:not leaving|can't leave)\b"),
    ("recording", r"\b(?:voice (?:note|memo|message)|recording)\b",
     r"\b(?:voice (?:note|memo|message)|recording)\b"),
    ("inquiry", r"\b(?:look into|investigate)\b", r"\b(?:look into|investigate)\b"),
    ("financial_risk", r"\b(?:panic|distressed|terrified)\b", r"\blose my (?:job|home)\b"),
    ("collateral", r"\bcollateral\b", r"\bcollateral\b"),
    ("tuition", r"\btuition\b", r"\btuition\b"),
    ("formula", r"\b(?:stolen formula|formula theft)\b", r"\bsteal the formula\b"),
)


def _confirmed(row, key, interval):
    start, end = interval
    if (not isinstance(row, dict) or row.get("status") != "confirmed" or row.get("dialogue_id") != key
            or row.get("speech_ms") != [start, end]):
        return False
    if row.get("origin") == "subtitle_track":
        window = row.get("caption_ms")
        return (isinstance(window, list) and len(window) == 2 and all(type(v) is int for v in window)
                and max(window[0], start) < min(window[1], end))
    confidence = row.get("confidence")
    point = row.get("pts_ms")
    return (row.get("origin") == "local_ocr" and type(point) is int and start <= point < end
            and type(confidence) in (int, float) and .9 <= confidence <= 1)


def visual_events(planner, sources, localized):
    from auto_clip.editing.output_first_story import observation_id
    from auto_clip.enhanced.localization import _terms

    rows = []
    for src in sources:
        ep = src.episode.episode_id
        for n, note in enumerate(src.observations, 1):
            visual = observation_id(ep, n)
            cue = localized.get(visual)
            native = src.edit_interval(note)
            keys = planner.bounds.dialogue.get(ep, ())
            if native is None:
                key = cue.get("dialogue_id") if isinstance(cue, dict) else None
                if (key not in keys or key not in planner.x.confirmed
                        or not _confirmed(cue, key, planner.lines[key][:2])):
                    continue
                keys = (key,)
            else:
                a, b = native.start_ms, native.end_ms
                if not 0 < b - a <= 8000:
                    continue
                keys = [k for k in keys if min(planner.lines[k][1], b) - max(planner.lines[k][0], a) >= 300]
            for kind, picture, spoken in _EVENTS:
                if not affirmed(picture, note.description):
                    continue
                matched = [k for k in keys if k not in planner.redundant
                           and (re.search(spoken, planner.lines[k][2].replace("’", "'"), re.IGNORECASE)
                                if kind == "restriction" else affirmed(spoken, planner.lines[k][2]))
                           and _terms(note.description).intersection(_terms(planner.lines[k][2]))]
                if len(matched) != 1:
                    continue
                key = matched[0]
                rows.append({"visual": visual, "kind": kind, "ref": key,
                             "speech_ms": list(planner.lines[key][:2]),
                             "timing": "source_overlap" if native else "dialogue_only",
                             "origin": "source" if native else cue["origin"]})
    return rows


class Evidence:
    """Apply the same requirements when comparing any two segment counts."""

    def __init__(self, planner, sources, localized):
        self.cast = Cast(planner)
        self.states = timeline(planner, self.cast, sources)
        self.links = dependencies(planner, self.cast, self.states)
        self.visual = visual_events(planner, sources, localized) if isinstance(localized, dict) else []

    def describe(self):
        return {"cast": self.cast.describe(), "states": self.states,
                "dependencies": self.links, "visual": self.visual}

    def score(self, seen):
        complete = [row for row in self.links if seen.issuperset(row["refs"])]
        linked = {key for row in complete for key in row["refs"]}
        connected = {r["ref"] for r in self.visual if r["ref"] in linked}
        return (len(complete), len(self.cast.links(seen)), len(connected))

    def protect(self, seen):
        rows = self.cast.links(seen) + self.links
        return {k for row in rows if seen.issuperset(row["refs"]) for k in row["refs"]}

    def review(self, decision, planner, groups, audit):
        from auto_clip.enhanced.narrative import _placed

        if not decision.changed_segments:
            return decision
        seen = _placed(planner, decision.selected.plan)
        audit["retained_relations"] = self.cast.links(seen)
        audit["retained_dependencies"] = audit_links(self.links, seen)
        audit["retained_visual"] = [r["visual"] for r in self.visual if r["ref"] in seen]
        audit["retained_states"] = [r for r in self.states["facts"] if seen.issuperset(r["refs"])]
        audit["peaks"] = peaks = []
        reactions = {r["refs"][0] for r in self.states["facts"] if r["state"] in {"defend", "alarm"}}
        for g in groups:
            refs = set(g["dialogue_ids"])
            expected = {"confrontation": "threat_response", "distress": "lock"}.get(g["kind"])
            cues = [r for r in self.visual if r["kind"] == expected and r["ref"] in refs]
            if (not g["sound_supported"] or not refs <= seen or not cues
                    or not reactions.intersection(refs) or len(set(g["strong_lines"]) & refs) < 2
                    or (g["kind"] == "confrontation" and not any(c["ref"] in reactions for c in cues))):
                continue
            g["multimodal"] = True
            peaks.append({"kind": g["kind"], "refs": g["dialogue_ids"], "strong": g["strong_lines"],
                          "reaction": sorted(reactions & refs), "visual": [r["visual"] for r in cues]})
        return decision.model_copy(update={"review_ids": tuple(sorted(set(decision.review_ids) | self.protect(seen)))})
