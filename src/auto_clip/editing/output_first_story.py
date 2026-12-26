"""Ground direct edit continuity in timed source evidence."""

from collections.abc import Iterator, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

from pydantic import Field

from auto_clip.models import BundleRenderSegment, DomainModel, Identifier, MsInterval

if TYPE_CHECKING:
    from auto_clip.editing.output_first import EditSource


STORY_JUMP_MS = 3_000
STORY_ENTRY_WINDOW_MS = 12_000
MAX_VISUAL_STORY_ANCHOR_MS = 30_000


def observation_id(episode_id: str, index: int) -> str:
    return f"{episode_id}:v{index}"


class _Transition(DomainModel):
    setup: Identifier
    entry: Identifier


class StorySpan(MsInterval):
    episode_id: Identifier
    evidence_id: Identifier


class StoryLink(DomainModel):
    setup: StorySpan
    entry: StorySpan


def story_evidence(
    sources: Sequence["EditSource"], *, max_visual_ms: int | None = None,
) -> dict[str, StorySpan]:
    evidence = {}
    for source in sources:
        episode = source.episode.episode_id
        for index, note in enumerate(source.observations, 1):
            if max_visual_ms is not None and note.end_ms - note.start_ms > max_visual_ms:
                continue
            span = source.edit_interval(note)
            if span is None:
                continue
            key = observation_id(episode, index)
            evidence[key] = StorySpan(
                episode_id=episode, evidence_id=key, start_ms=span.start_ms, end_ms=span.end_ms,
            )
        if source.transcript and source.transcript.trustworthy:
            for line in source.transcript.utterances:
                span = source.edit_interval(line)
                if span is None:
                    continue
                key = f"{episode}:{line.utterance_id}"
                evidence[key] = StorySpan(
                    episode_id=episode, evidence_id=key, start_ms=span.start_ms, end_ms=span.end_ms,
                )
    return evidence


class StoryProof(DomainModel):
    opening: StorySpan
    payoff: StorySpan
    transitions: tuple[StoryLink, ...] = Field(max_length=7)
    retained: tuple[StorySpan, ...] = Field(default=(), max_length=24)

    def references(self) -> Iterator[tuple[str, StorySpan]]:
        yield "opening", self.opening
        yield "payoff", self.payoff
        for link in self.transitions:
            yield "transition setup", link.setup
            yield "transition entry", link.entry
        for span in self.retained:
            yield "retained beat", span

    def coverage(
        self, segments: Sequence[BundleRenderSegment],
    ) -> dict[int, tuple[int, int]]:
        required: dict[int, tuple[int, int]] = {}

        def include(span: StorySpan, role: str) -> int:
            for index, part in enumerate(segments):
                if (
                    part.episode_id == span.episode_id
                    and part.source_start_ms <= span.start_ms < span.end_ms <= part.source_end_ms
                ):
                    start, end = required.get(index, (span.start_ms, span.end_ms))
                    required[index] = min(start, span.start_ms), max(end, span.end_ms)
                    return index
            raise ValueError(
                f"story {role} evidence {span.evidence_id!r} "
                f"[{span.start_ms}, {span.end_ms}) is not fully included in the edit"
            )

        def check_head(span: StorySpan, index: int, description: str) -> None:
            start = segments[index].source_start_ms
            if span.start_ms - start > STORY_ENTRY_WINDOW_MS:
                raise ValueError(
                    f"{description}: {span.evidence_id} starts at {span.start_ms} ms, "
                    f"aligned cut starts at {start} ms (limit {STORY_ENTRY_WINDOW_MS} ms). "
                    "Choose an eligible first anchor."
                )

        opening = include(self.opening, "opening")
        if opening != 0:
            raise ValueError("story opening evidence must be near the start of the first segment")
        check_head(self.opening, opening, "story opening evidence must be near the start of the first segment")
        if include(self.payoff, "payoff") != len(segments) - 1:
            raise ValueError("story payoff evidence must be in the final segment")
        covered = set()
        for link in self.transitions:
            setup = include(link.setup, "transition setup")
            entry = include(link.entry, "transition entry")
            if setup >= entry:
                raise ValueError("story transition setup must precede the entry segment")
            check_head(link.entry, entry, f"story transition entry must be near the start of segment {entry+1}")
            if entry in covered:
                raise ValueError(f"duplicate continuity evidence for segment {entry+1}")
            covered.add(entry)
        for index, (previous, current) in enumerate(pairwise(segments), 1):
            if index not in covered and (
                current.episode_id != previous.episode_id
                or current.source_start_ms - previous.source_end_ms >= STORY_JUMP_MS
            ):
                raise ValueError(f"missing continuity evidence for segment {index+1}")
        for span in self.retained:
            include(span, "retained beat")
        return required


class StoryContract(DomainModel):
    opening: Identifier
    payoff: Identifier
    transitions: tuple[_Transition, ...] = Field(max_length=7)

    def resolve(self, sources: Sequence["EditSource"]) -> StoryProof:
        evidence = story_evidence(sources)

        def lookup(role: str, reference: str) -> StorySpan:
            if reference not in evidence:
                raise ValueError(f"story {role} uses unknown evidence ID {reference[:120]!r}")
            return evidence[reference]

        return StoryProof(
            opening=lookup("opening", self.opening),
            payoff=lookup("payoff", self.payoff),
            transitions=tuple(
                StoryLink(
                    setup=lookup("transition setup", link.setup),
                    entry=lookup("transition entry", link.entry),
                )
                for link in self.transitions
            ),
        )
