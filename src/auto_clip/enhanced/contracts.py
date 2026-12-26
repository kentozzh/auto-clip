"""Bounded, frozen intermediate records. All intervals are on the source playback axis."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from auto_clip.editing.output_first import EditPlan
from auto_clip.models import DomainModel, Identifier, MsInterval, Sha256

Refs = Annotated[tuple[Identifier, ...], Field(max_length=32)]


class DialogueEvidence(MsInterval):
    episode_id: Identifier
    evidence_id: str | None = None
    text: str
    sources: tuple[str, ...]
    alignment: Literal["asr", "consistent", "conflict", "supplemental"]
    selectable: bool = False

    @model_validator(mode="after")
    def original_only(self):
        if self.selectable and (
            "asr" not in self.sources or not self.evidence_id or self.alignment == "supplemental"
        ):
            raise ValueError("Only existing ASR anchors can be selected")
        return self


class CutContext(DomainModel):
    episode_id: Identifier
    ms: int
    radius_ms: int = Field(default=750, ge=0, le=2000)
    dialogue: tuple[DialogueEvidence, ...] = ()
    origin: str = "unknown"
    shot_ms: tuple[int, ...] = ()
    silence: tuple[MsInterval, ...] = ()
    errors: tuple[str, ...] = ()


class SceneUnit(MsInterval):
    episode_id: Identifier
    scene_id: Identifier
    dialogue_ids: tuple[str, ...] = ()
    visual_ids: tuple[str, ...] = ()
    caption_confirmed_ids: tuple[str, ...] = ()
    entry_ids: tuple[str, ...] = ()
    exit_ids: tuple[str, ...] = ()
    context: tuple[str, ...] = ()


class Anchor(DomainModel):
    first: Identifier
    last: Identifier
    setup: Identifier | None = None


class Proposal(DomainModel):
    segments: tuple[Anchor, ...] = Field(min_length=2, max_length=8)


class Link(DomainModel):
    cause: Identifier
    effect: Identifier


class Intent(DomainModel):
    conflict: str = Field(default="", max_length=512)
    state: Literal["introduced", "escalating", "investigating", "revealed", "resolved",
                   "unknown"] = "unknown"
    links: tuple[Link, ...] = Field(default=(), max_length=12)
    required: Refs = ()
    highlights: Refs = ()
    redundant: Refs = ()
    opening: Identifier | None = None
    ending: Identifier | None = None
    candidates: tuple[Proposal, ...] = Field(default=(), max_length=2)


class Candidate(DomainModel):
    plan: EditPlan
    anchors: tuple[Anchor, ...] = ()
    round_no: int = 1
    repair_id: str | None = None
    origin: Literal["base", "alternate", "enhanced", "repair"] = "base"


class CutIssue(DomainModel):
    segment: int = Field(ge=0)
    kind: Identifier
    edge: Literal["first", "last", "setup"]
    evidence: str | None = None
    confirmed: bool = True


class MotionCue(MsInterval):
    episode_id: Identifier
    source_hash: Sha256
    kind: Literal["confrontation", "distress", "impact"]
    peak_ms: int
    sound_ms: int | None = None

    @model_validator(mode="after")
    def on_clock(self):
        if not self.start_ms <= self.peak_ms < self.end_ms or self.end_ms - self.start_ms > 1200:
            raise ValueError("Motion peak outside measured frames")
        if self.kind == "impact":
            if self.sound_ms is None or not self.peak_ms <= self.sound_ms < self.end_ms:
                raise ValueError("Impact requires a sound tail")
        elif self.sound_ms is not None:
            raise ValueError("Motion alone cannot identify the sound source")
        return self


class Decision(DomainModel):
    selected: Candidate
    reason: str
    changed_segments: tuple[int, ...] = ()
    scores: dict[str, tuple[int, ...]]
    review_ids: tuple[Identifier, ...] = ()
    motion: tuple[MotionCue, ...] = Field(default=(), max_length=9)
    blocked: dict[str, tuple[Identifier, ...]] = Field(default_factory=dict)
