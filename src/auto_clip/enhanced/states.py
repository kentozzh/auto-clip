"""Local changes of intention or stakes. Pronouns are never global character IDs."""

import itertools
import re
from dataclasses import dataclass

_PRESSURE = re.compile(r"\b(?:won['’]t let me|can['’]t leave|not leaving|have to stay|no choice)\b", re.IGNORECASE)
_LEAVE = re.compile(
    r"^(?:this time |now )?I(?:['’]m| am|['’]ll| will)? (?:really |finally )?"
    r"(?:quit(?:ting)?|leav(?:e|ing)|resign(?:ing)?)(?: my job| this job| today| now)?[.!]*$",
    re.IGNORECASE,
)
_STAY = re.compile(
    r"^I(?:['’]ll| will| have to| must|['’]m| am)\b(?: (?:just|have to|keep|still|really)){0,3} "
    r"(?:stay(?:ing)?|put(?:ting)? up with|"
    r"stick(?:ing)? (?:it out|around)|keep working|endure)\b", re.IGNORECASE,
)
_LOSS = re.compile(
    r"^I(?:(?:['’]m| am) (?:going to|gonna|about to)|['’]ll| will| might| could) "
    r"(?:lose my (?:job|home)|be fired)[.!]*$", re.IGNORECASE,
)
_COST = re.compile(r"\b(?:no money|no roof|can['’]t afford|no food|can['’]t pay)\b", re.IGNORECASE)
_DEPENDENTS = re.compile(r"\b(?:kids|children|family|daughter|son)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Turn:
    kind: str
    refs: tuple
    actor: str | None
    before: str
    after: str


def _change(text):
    """Require both sides of the update and its local motivation in source order."""
    for i, line in enumerate(text[:-1]):
        tail = " ".join(text[i + 1:])
        if (_LEAVE.search(line) and _STAY.search(tail) and "?" not in tail
                and _PRESSURE.search(" ".join(text[:i]))):
            return "reversal", "intends_to_leave", "resigned_to_stay"
        if _LOSS.search(line):
            cost = _COST.search(tail)
            if cost and _DEPENDENTS.search(tail, cost.end()):
                return "stakes", "fears_loss", "dependents_at_risk"
    return None


def turns(planner, sources):
    speakers = {f"{s.episode.episode_id}:{u.utterance_id}": u.speaker_id for s in sources if s.transcript
                for u in s.transcript.utterances}
    for refs in planner.blocks:
        if not 3 <= len(refs) <= 6:
            continue
        lines = [planner.lines[k] for k in refs]
        if (lines[-1][1] - lines[0][0] > 12000
                or any(not 0 <= b[0] - a[1] <= 2500 for a, b in itertools.pairwise(lines))):
            continue
        change = _change([t.strip() for _, _, t in lines])
        identities = {speakers.get(k) for k in refs}
        if not change or len(identities - {None}) > 1:
            continue
        speaker = speakers.get(refs[0]) if len(identities) == 1 else None
        yield Turn(change[0], tuple(refs), speaker, *change[1:])


def describe(changes, seen):
    return [{
        "kind": t.kind, "episode": t.refs[0].rsplit(":", 1)[0],
        "speaker_id": t.actor, "scope": "episode_speaker" if t.actor else "local_dialogue",
        "before": t.before, "after": t.after, "dialogue_ids": list(t.refs),
        "missing": [k for k in t.refs if k not in seen],
    } for t in changes]
