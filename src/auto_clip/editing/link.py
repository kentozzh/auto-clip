"""Ground one cross-episode story graph in previously validated episode evidence."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, ValidationError

from auto_clip.config import MODEL_CAPABILITIES, ModelProfile
from auto_clip.models import (
    BundleClipPolicy,
    BundleEvidence,
    BundleEvidenceLocation,
    DomainModel,
    StoryAnchor,
    StoryEventLink,
    StoryGraph,
)
from auto_clip.providers.base import CallContext, ModelRequest, MultimodalBackend, ProviderError

SCHEMA_VERSION = "2"
PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "link.md"


class _ModelEventLink(StoryEventLink):
    evidence: tuple[BundleEvidenceLocation, ...] = ()


class _ChronologicalEventLink(DomainModel):
    kind: Literal["prerequisite", "payoff"]
    earlier_event: StoryAnchor
    later_event: StoryAnchor
    uncertain: bool = False

    def as_domain_link(self) -> _ModelEventLink:
        start, end = self.earlier_event, self.later_event
        if self.kind == "prerequisite":
            start, end = end, start
        return _ModelEventLink(
            kind=self.kind, from_event=start, to_event=end, uncertain=self.uncertain
        )


class _LinkResponse(StoryGraph):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["2"]
    event_links: tuple[_ChronologicalEventLink | _ModelEventLink, ...] = ()


class _LinkWireResponse(_LinkResponse):
    event_links: tuple[_ChronologicalEventLink, ...] = ()


def _provider_schema() -> dict[str, Any]:
    schema = deepcopy(_LinkWireResponse.model_json_schema())

    def prune(value: Any) -> None:
        if isinstance(value, dict):
            if "const" in value:
                value["enum"] = [value.pop("const")]
            for unsupported in ("pattern", "exclusiveMinimum", "minLength"):
                value.pop(unsupported, None)
            for child in value.values():
                prune(child)
        elif isinstance(value, list):
            for child in value:
                prune(child)

    prune(schema)
    return schema


def _invalid(message: str) -> ProviderError:
    return ProviderError(message, code="invalid_model_output", stage="arc_linking")


def _with_endpoint_locations(bundle: BundleEvidence, response: _LinkResponse) -> StoryGraph:
    source_events = {
        (item.episode.episode_id, item.episode.asset.sha256, event.event_id): event
        for item in bundle.items
        for event in item.evidence.events.events
    }
    links = []
    for proposal in response.event_links:
        link = (
            proposal.as_domain_link() if isinstance(proposal, _ChronologicalEventLink) else proposal
        )
        if link.from_event.episode_id == link.to_event.episode_id:
            earlier, later = (
                (link.to_event, link.from_event) if link.kind == "prerequisite"
                else (link.from_event, link.to_event)
            )
            left = source_events.get((earlier.episode_id, earlier.source_hash, earlier.event_id))
            right = source_events.get((later.episode_id, later.source_hash, later.event_id))
            if left is None or right is None:
                raise _invalid("story graph references an unknown source event")
            if left.start_ms >= right.start_ms:
                continue
            if link.kind == "prerequisite" and earlier.event_id in right.prerequisite_event_ids:
                continue
        endpoints = {
            (anchor.episode_id, anchor.source_hash, anchor.event_id)
            for anchor in (link.from_event, link.to_event)
        }
        cited = {
            (location.episode_id, location.source_hash, location.evidence_id)
            for location in link.evidence if location.kind == "event"
        }
        if cited - endpoints:
            raise _invalid("story link cites a different event as endpoint evidence")
        locations = [location for location in link.evidence if location.kind != "event"]
        for episode_id, source_hash, event_id in sorted(endpoints):
            event = source_events.get((episode_id, source_hash, event_id))
            if event is None:
                raise _invalid("story graph references an unknown source event")
            locations.append(BundleEvidenceLocation(
                kind="event", evidence_id=event_id, episode_id=episode_id,
                source_hash=source_hash, start_ms=event.start_ms, end_ms=event.end_ms,
            ))
        links.append(StoryEventLink.model_validate(link.model_dump() | {"evidence": locations}))
    return StoryGraph.model_validate({
        **response.model_dump(exclude={"schema_version", "event_links"}), "event_links": links,
    })


def _ground_graph(bundle: BundleEvidence, graph: StoryGraph) -> StoryGraph:
    if graph.bundle_hash != bundle.bundle.bundle_hash:
        raise _invalid("story graph bundle_hash differs from input")
    episodes = {item.episode.episode_id: item for item in bundle.items}
    events = {
        (item.episode.episode_id, event.event_id): event
        for item in bundle.items
        for event in item.evidence.events.events
    }
    characters = {
        (item.episode.episode_id, character.character_id)
        for item in bundle.items
        for character in item.evidence.events.characters
    }

    def position(anchor: StoryAnchor) -> tuple[int, int]:
        item = episodes.get(anchor.episode_id)
        event = events.get((anchor.episode_id, anchor.event_id))
        if item is None or event is None or item.episode.asset.sha256 != anchor.source_hash:
            raise _invalid("story graph references an unknown source event")
        return item.episode.episode_index, event.start_ms

    def check_location(location) -> None:
        item = episodes.get(location.episode_id)
        if item is None or item.episode.asset.sha256 != location.source_hash:
            raise _invalid("story evidence cites another episode or hash")
        evidence = item.evidence
        collection = {
            "word": (entry for entry in evidence.transcript.words),
            "utterance": (entry for entry in evidence.transcript.utterances),
            "shot": (entry for entry in evidence.boundaries.shots),
            "keyframe": (entry for entry in evidence.boundaries.keyframes),
            "event": (entry for entry in evidence.events.events),
        }[location.kind]
        id_field = {
            "word": "word_id",
            "utterance": "utterance_id",
            "shot": "shot_id",
            "keyframe": "frame_id",
            "event": "event_id",
        }[location.kind]
        source = next(
            (entry for entry in collection if getattr(entry, id_field) == location.evidence_id),
            None,
        )
        if source is None:
            raise _invalid("story evidence cites an unknown local ID")
        start = source.time_ms if location.kind == "keyframe" else source.start_ms
        end = start + 1 if location.kind == "keyframe" else source.end_ms
        if not start <= location.start_ms < location.end_ms <= end:
            raise _invalid("story evidence time differs from local source")

    prerequisites: dict[StoryAnchor, list[StoryAnchor]] = defaultdict(list)
    for link in graph.event_links:
        first, later = position(link.from_event), position(link.to_event)
        if link.from_event == link.to_event:
            raise _invalid("story event cannot link to itself")
        if link.kind == "prerequisite":
            if later >= first:
                raise _invalid("story prerequisite must point to an earlier event")
            prerequisites[link.from_event].append(link.to_event)
        elif first >= later:
            raise _invalid("story payoff must point to a later event")
        for location in link.evidence:
            check_location(location)
        cited_episodes = {location.episode_id for location in link.evidence}
        if not {link.from_event.episode_id, link.to_event.episode_id} <= cited_episodes:
            raise _invalid("story link needs evidence from both endpoint episodes")
        for anchor in (link.from_event, link.to_event):
            if not any(
                location.episode_id == anchor.episode_id
                and location.source_hash == anchor.source_hash
                and location.kind == "event"
                and location.evidence_id == anchor.event_id
                for location in link.evidence
            ):
                raise _invalid("story link evidence must cite each endpoint event")

    visiting: set[StoryAnchor] = set()
    done: set[StoryAnchor] = set()

    def visit(anchor: StoryAnchor) -> None:
        if anchor in visiting:
            raise _invalid("story prerequisite cycle")
        if anchor in done:
            return
        visiting.add(anchor)
        for prior in prerequisites.get(anchor, ()):
            visit(prior)
        visiting.remove(anchor)
        done.add(anchor)

    for anchor in prerequisites:
        visit(anchor)

    character_links = []
    for link in graph.character_links:
        for character in (link.from_character, link.to_character):
            item = episodes.get(character.episode_id)
            if (character.episode_id, character.character_id) not in characters or (
                item is None or item.episode.asset.sha256 != character.source_hash
            ):
                raise _invalid("story character link cites an unknown character")
        if link.from_character.episode_id == link.to_character.episode_id:
            raise _invalid("story character link must span episodes")
        locations = []
        for location in link.evidence:
            try:
                check_location(location)
            except ProviderError:
                continue
            locations.append(location)
        if not locations:
            continue
        if len(locations) != len(link.evidence):
            link = link.model_copy(update={"evidence": tuple(locations), "uncertain": True})
        if not link.uncertain and (
            {location.episode_id for location in link.evidence}
            != {link.from_character.episode_id, link.to_character.episode_id}
            or not {location.kind for location in link.evidence} & {"word", "utterance"}
            or not {location.kind for location in link.evidence} & {"shot", "keyframe"}
        ):
            link = link.model_copy(update={"uncertain": True})
        character_links.append(link)

    seen_arcs: set[str] = set()
    valid_arcs = []
    invalid_arcs = []
    for arc in graph.arcs:
        if arc.arc_id in seen_arcs:
            raise _invalid("story arc IDs must be unique")
        seen_arcs.add(arc.arc_id)
        try:
            positions = [position(ref) for ref in arc.event_refs]
            if len(positions) < 3 or positions != sorted(set(positions)):
                raise _invalid("story arc events must be distinct and chronological")
            indices = sorted({index for index, _ in positions})
            if not 2 <= len(indices) <= 4 or indices != list(range(indices[0], indices[-1] + 1)):
                raise _invalid("story arc must span two to four consecutive episodes")
            if (
                position(arc.opening_event) != positions[0]
                or position(arc.ending_event) != positions[-1]
                or not positions[0] < position(arc.highlight_event) < positions[-1]
            ):
                raise _invalid("story arc opening, highlight and ending must follow chronology")
        except ProviderError as exc:
            invalid_arcs.append(exc)
        else:
            valid_arcs.append(arc)
    if invalid_arcs and not valid_arcs:
        raise invalid_arcs[0]
    return graph.model_copy(update={"character_links": tuple(character_links), "arcs": tuple(valid_arcs)})


async def link_story(
    bundle: BundleEvidence,
    backend: MultimodalBackend,
    profile: ModelProfile,
    context: CallContext,
    *,
    policy: BundleClipPolicy | None = None,
) -> StoryGraph:
    """Ask one configured model for links, then verify every claim locally."""
    capability = MODEL_CAPABILITIES.get(profile.model)
    if context.role != "arc_linking" or capability is None or "arc_linking" not in capability.roles:
        raise ValueError("arc_linking requires a capable configured profile and call context")
    from auto_clip.editing.validation import suggest_adjacent_windows

    episodes = []
    frames = []
    for item in bundle.items:
        evidence = item.evidence
        episodes.append(
            {
                "episode_id": item.episode.episode_id,
                "episode_index": item.episode.episode_index,
                "source_hash": evidence.source_hash,
                "duration_ms": evidence.source_duration_ms,
                "events": [event.model_dump(mode="json") for event in evidence.events.events],
                "characters": [
                    character.model_dump(mode="json") for character in evidence.events.characters
                ],
                "utterances": [
                    utterance.model_dump(mode="json")
                    for utterance in evidence.transcript.utterances
                ],
                "keyframes": [
                    {"frame_id": frame.frame_id, "time_ms": frame.time_ms}
                    for frame in evidence.boundaries.keyframes[:2]
                ],
            }
        )
        frames.extend(frame.media for frame in evidence.boundaries.keyframes[:2])
    request = ModelRequest(
        role="arc_linking",
        prompt=PROMPT.read_text(encoding="utf-8"),
        media=tuple(frames),
        payload={
            "schema_version": SCHEMA_VERSION,
            "bundle_hash": bundle.bundle.bundle_hash,
            "episodes": episodes,
            "adjacent_windows": suggest_adjacent_windows(bundle, policy or BundleClipPolicy()),
        },
        output_schema=_provider_schema(),
    )
    result = await backend.generate(request, profile, context)
    try:
        response = _LinkResponse.model_validate(result.data)
    except ValidationError:
        raise _invalid("story model returned malformed structured output") from None
    graph = _with_endpoint_locations(bundle, response)
    return _ground_graph(bundle, graph)
