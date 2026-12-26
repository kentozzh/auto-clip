"""Evidence-grounded planning for a chronological, multi-episode story arc."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from auto_clip.config import MODEL_CAPABILITIES, ModelProfile
from auto_clip.editing.planning import (
    _covered,
    _evidence_index,
    _optional_visual_transition,
    _source_end,
)
from auto_clip.models import (
    BundleCandidateBatch,
    BundleCandidateRejection,
    BundleClipCandidate,
    BundleClipPolicy,
    BundleEvidence,
    BundleEvidenceLocation,
    BundleProblem,
    BundleQualityAssessment,
    BundleQualityEvidence,
    BundleRepairInstruction,
    BundleSourceSegment,
    QualityDimension,
    QualityScores,
    StoryAnchor,
    StoryGraph,
)
from auto_clip.providers.base import CallContext, ModelRequest, MultimodalBackend, ProviderError

_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
_DIMENSIONS = (
    "opening_hook",
    "comprehensibility",
    "conflict_progression",
    "highlight",
    "ending_suspense",
    "continuity",
)
_MAX_QUALITY_INTERVAL_OVERHANG_MS = 250


class _ModelCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(min_length=1)
    arc_id: str = Field(min_length=1)
    bundle_hash: str
    segments: tuple[BundleSourceSegment, ...] = Field(min_length=2, max_length=8)
    quality: BundleQualityAssessment
    ranking_reason: str = Field(min_length=1)
    risks: tuple[str, ...] = ()
    version: int = Field(default=1, strict=True, ge=1)


class _PlanningResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2"]
    candidates: tuple[_ModelCandidate, ...] = Field(max_length=3)
    empty_reason: str | None


class _WindowEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: QualityDimension
    explanation: str = Field(min_length=1)
    event_refs: tuple[str, ...] = Field(min_length=1)
    uncertain: bool = False


class _WindowGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_id: str
    scores: QualityScores
    evidence: tuple[_WindowEvidence, ...]
    ranking_reason: str = Field(min_length=1)
    risks: tuple[str, ...] = ()


class _WindowResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2"]
    candidates: tuple[_WindowGrade, ...] = Field(max_length=3)
    empty_reason: str | None


@dataclass(frozen=True)
class _LockedWindow:
    arc_id: str
    segments: tuple[BundleSourceSegment, ...]
    locations: dict[str, BundleEvidenceLocation]


def _schema(response_model: type[BaseModel] = _PlanningResponse) -> dict:
    schema = deepcopy(response_model.model_json_schema())

    def prune(value: object) -> None:
        if isinstance(value, dict):
            if "const" in value:
                value["enum"] = [value.pop("const")]
            for key in ("pattern", "exclusiveMinimum", "minLength"):
                value.pop(key, None)
            for child in value.values():
                prune(child)
        elif isinstance(value, list):
            for child in value:
                prune(child)

    prune(schema)
    return schema


def _problem(message: str, category: str = "narrative_direction") -> BundleProblem:
    return BundleProblem(
        code="candidate_invalid", stage="edit_planning", message=message, category=category
    )


def _arc_with_prerequisites(
    anchors: tuple[StoryAnchor, ...], evidence: BundleEvidence, graph: StoryGraph
) -> set[StoryAnchor]:
    prerequisites: dict[StoryAnchor, set[StoryAnchor]] = defaultdict(set)
    for item in evidence.items:
        for event in item.evidence.events.events:
            anchor = StoryAnchor(
                episode_id=item.episode.episode_id,
                source_hash=item.episode.asset.sha256,
                event_id=event.event_id,
            )
            prerequisites[anchor].update(
                anchor.model_copy(update={"event_id": prior}) for prior in event.prerequisite_event_ids
            )
    for link in graph.event_links:
        if link.kind == "prerequisite" and not link.uncertain:
            prerequisites[link.from_event].add(link.to_event)
    included = set(anchors)
    pending = list(included)
    while pending:
        prior = prerequisites[pending.pop()] - included
        pending.extend(prior)
        included.update(prior)
    return included


def _contextual_prefix(segments, opening: StoryAnchor) -> BundleSourceSegment | None:
    if len(segments) < 3:
        return None
    prefix, following = segments[:2]
    if (
        prefix.episode_id == following.episode_id == opening.episode_id
        and prefix.source_hash == following.source_hash == opening.source_hash
        and prefix.end_ms <= following.start_ms
        and prefix.end_ms - prefix.start_ms <= 25000
    ):
        return prefix
    return None


def _lock_windows(evidence, graph, suggestions):
    locked: dict[str, _LockedWindow] = {}
    payload = []
    sources = {item.episode.episode_id: item for item in evidence.items}
    for arc in graph.arcs:
        opening_source = sources.get(arc.opening_event.episode_id)
        if opening_source is None:
            continue
        opening = next(
            (event for event in opening_source.evidence.events.events
             if event.event_id == arc.opening_event.event_id),
            None,
        )
        if opening is None:
            continue
        durations = set()
        for suggestion in suggestions:
            if (
                suggestion["opening_event"]["episode_id"] != arc.opening_event.episode_id
                or suggestion["segments"][0]["start_ms"] > opening.start_ms
                or suggestion["ending_event"] != arc.ending_event.model_dump()
                or suggestion["duration_ms"] in durations
            ):
                continue
            allowed = _arc_with_prerequisites(arc.event_refs, evidence, graph)
            locations = {}
            anchors = []
            segments = []
            dialogue = []
            ranges = tuple(BundleSourceSegment.model_validate(raw) for raw in suggestion["segments"])
            prefix = _contextual_prefix(ranges, arc.opening_event)
            for segment in ranges:
                source = sources[segment.episode_id]
                retained_ids = []
                for event in source.evidence.events.events:
                    anchor = StoryAnchor(
                        episode_id=segment.episode_id,
                        source_hash=segment.source_hash,
                        event_id=event.event_id,
                    )
                    if (anchor not in allowed and segment != prefix) or not (
                        segment.start_ms <= event.start_ms < event.end_ms <= segment.end_ms
                    ):
                        continue
                    alias = f"ref-{len(anchors) + 1}"
                    retained_ids.append(event.event_id)
                    locations[alias] = BundleEvidenceLocation(
                        episode_id=segment.episode_id, source_hash=segment.source_hash,
                        evidence_id=event.event_id, kind="event",
                        start_ms=event.start_ms, end_ms=event.end_ms,
                    )
                    anchors.append({
                        "ref": alias, "episode_id": segment.episode_id,
                        "event_id": event.event_id, "action": event.action,
                        "change": event.change, "facts": event.facts,
                        "unresolved_question": event.unresolved_question,
                        "dialogue_grounding": event.dialogue_grounding,
                    })
                segments.append(segment.model_copy(update={"evidence_ids": tuple(retained_ids)}))
                dialogue.append({
                    "episode_id": segment.episode_id,
                    "utterances": [
                        {"start_ms": part.start_ms, "end_ms": part.end_ms, "text": part.text}
                        for part in source.evidence.transcript.utterances
                        if segment.start_ms <= part.start_ms < part.end_ms <= segment.end_ms
                    ],
                })
            if not all(segment.evidence_ids for segment in segments):
                continue
            retained = {
                (item.episode_id, item.source_hash, item.evidence_id) for item in locations.values()
            }
            if any((item.episode_id, item.source_hash, item.event_id) not in retained
                   for item in (arc.opening_event, arc.highlight_event, arc.ending_event)):
                continue
            durations.add(suggestion["duration_ms"])
            window_id = f"window-{len(payload) + 1}"
            locked[window_id] = _LockedWindow(arc.arc_id, tuple(segments), locations)
            payload.append({
                "window_id": window_id, "duration_ms": suggestion["duration_ms"],
                "arc_question": arc.unresolved_question,
                "opening_event": arc.opening_event.model_dump(),
                "ending_event": suggestion["ending_event"],
                "events": anchors,
                "retained_asr": dialogue,
                "has_prelude": bool(prefix),
                "removed_cutaway": suggestion.get("removed_cutaway", False),
            })
    return locked, payload


def _compile_grades(response: _WindowResponse, locked: dict[str, _LockedWindow], bundle_hash: str):
    candidates = []
    rejected = []
    for grade in response.candidates:
        window = locked.get(grade.window_id)
        if window is None or any(
            ref not in window.locations for item in grade.evidence for ref in item.event_refs
        ):
            rejected.append(BundleCandidateRejection(candidate_id=grade.window_id, reasons=(
                _problem("Window grade cited an unknown window or source event", "uncertainty"),
            )))
            continue
        candidates.append(_ModelCandidate(
            candidate_id=grade.window_id, arc_id=window.arc_id, bundle_hash=bundle_hash,
            segments=window.segments, ranking_reason=grade.ranking_reason, risks=grade.risks,
            quality=BundleQualityAssessment(scores=grade.scores, evidence=tuple(
                BundleQualityEvidence(
                    dimension=item.dimension, explanation=item.explanation,
                    uncertain=item.uncertain,
                    locations=tuple(window.locations[ref] for ref in item.event_refs),
                ) for item in grade.evidence
            )),
        ))
    return tuple(candidates), rejected


def _bound_quality_evidence(item: _ModelCandidate, evidence: BundleEvidence) -> _ModelCandidate:
    sources = {
        (entry.episode.episode_id, entry.episode.asset.sha256): _evidence_index(entry.evidence)
        for entry in evidence.items
    }
    bounded = []
    for quality in item.quality.evidence:
        locations = []
        for location in quality.locations:
            source_key = (location.episode_id, location.source_hash)
            source = sources.get(source_key, {})
            interval = source.get(location.evidence_id)
            overlaps = []
            if interval is not None and interval[0] == location.kind:
                for segment in item.segments:
                    if (segment.episode_id, segment.source_hash) != source_key:
                        continue
                    start = max(interval[1], segment.start_ms, location.start_ms)
                    end = min(interval[2], segment.end_ms, location.end_ms)
                    if (
                        start < end
                        and start - location.start_ms + location.end_ms - end
                        <= _MAX_QUALITY_INTERVAL_OVERHANG_MS
                        and 2 * (end - start) >= location.end_ms - location.start_ms
                    ):
                        overlaps.append(
                            location.model_copy(update={"start_ms": start, "end_ms": end})
                        )
            # Keep a wholly unsupported reference so the existing validator rejects it.
            locations.extend(overlaps or [location])
        bounded.append(quality.model_copy(update={"locations": tuple(locations)}))
    return item.model_copy(
        update={"quality": item.quality.model_copy(update={"evidence": tuple(bounded)})}
    )


def _valid_candidate(
    item: _ModelCandidate,
    evidence: BundleEvidence,
    graph: StoryGraph,
    policy: BundleClipPolicy,
    repair: BundleRepairInstruction | None,
    *,
    max_duration_ms: int | None = None,
    allow_existing_version: bool = False,
) -> tuple[BundleProblem, ...]:
    problems: list[BundleProblem] = []
    bundle_hash = evidence.bundle.bundle_hash
    sources = {entry.episode.episode_id: entry for entry in evidence.items}
    arc = next((entry for entry in graph.arcs if entry.arc_id == item.arc_id), None)
    segments = item.segments

    if item.bundle_hash != bundle_hash or graph.bundle_hash != bundle_hash:
        problems.append(
            _problem("Candidate or story graph bundle hash differs from input", "technical")
        )
    if arc is None:
        problems.append(_problem("Candidate cites an unknown story arc", "missing_context"))
    if repair is None:
        if item.version != 1 and not allow_existing_version:
            problems.append(_problem("Initial candidate version must be 1", "technical"))
    else:
        if repair.bundle_hash != bundle_hash or item.candidate_id != repair.candidate_id:
            problems.append(_problem("Repair changes bundle or candidate identity", "technical"))
        if item.version != repair.version or item.arc_id != repair.base_candidate.arc_id:
            problems.append(_problem("Repair changes version or story arc", "technical"))
        base = repair.base_candidate.segments
        if len(segments) != len(base):
            problems.append(_problem("Repair changes segment count", "boundary"))
        for n, (new, old) in enumerate(zip(segments, base, strict=False)):
            if n not in repair.editable_segment_indices and new != old:
                problems.append(_problem(f"Repair changes non-editable segment {n}", "boundary"))
            if n in repair.editable_segment_indices and not any(
                allowed.episode_id == new.episode_id
                and allowed.source_hash == new.source_hash
                and allowed.start_ms <= new.start_ms
                and new.end_ms <= allowed.end_ms
                for allowed in repair.allowed_source_ranges
            ):
                problems.append(
                    _problem(f"Repair segment {n} is outside allowed source ranges", "boundary")
                )

    duration = sum(segment.end_ms - segment.start_ms for segment in segments)
    if not policy.min_duration_ms <= duration <= (max_duration_ms or policy.max_duration_ms):
        problems.append(
            _problem("Retained duration is outside 120–179 second planning bounds", "boundary")
        )
    if len(segments) > policy.max_segments:
        problems.append(_problem("Too many source segments", "boundary"))

    by_episode: dict[str, list[BundleSourceSegment]] = defaultdict(list)
    cited_events: set[StoryAnchor] = set()
    previous_order = (-1, -1)
    previous_end = -1
    for segment in segments:
        source = sources.get(segment.episode_id)
        if source is None or source.episode.asset.sha256 != segment.source_hash:
            problems.append(
                _problem("Segment cites an unknown episode or source hash", "technical")
            )
            continue
        order = (source.episode.episode_index, segment.start_ms)
        if order < previous_order or (
            order[0] == previous_order[0] and segment.start_ms < previous_end
        ):
            problems.append(_problem("Segments reverse or overlap source chronology", "boundary"))
        previous_order, previous_end = order, segment.end_ms
        if segment.end_ms > _source_end(source.evidence):
            problems.append(_problem("Segment extends beyond observed source video", "boundary"))
        index = _evidence_index(source.evidence)
        has_anchor = False
        has_event = False
        for evidence_id in segment.evidence_ids:
            found = index.get(evidence_id)
            if found is None:
                problems.append(_problem(f"Unknown local evidence ID {evidence_id}", "uncertainty"))
                continue
            kind, start, end = found
            if not (segment.start_ms < end and start < segment.end_ms):
                problems.append(
                    _problem(f"Evidence {evidence_id} lies outside its segment", "missing_context")
                )
                continue
            if kind in {"word", "utterance", "shot", "keyframe", "event"}:
                has_anchor = True
            if kind == "event" and segment.start_ms <= start and end <= segment.end_ms:
                has_event = True
                cited_events.add(
                    StoryAnchor(
                        episode_id=segment.episode_id,
                        source_hash=segment.source_hash,
                        event_id=evidence_id,
                    )
                )
        if not has_anchor:
            problems.append(_problem("Segment lacks a real retained source anchor", "uncertainty"))
        if not has_event:
            problems.append(
                _problem("Segment lacks a fully retained story event", "missing_context")
            )
        by_episode[segment.episode_id].append(segment)

    episode_indices = sorted(sources[episode_id].episode.episode_index for episode_id in by_episode)
    if not 2 <= len(episode_indices) <= 4 or episode_indices != list(
        range(episode_indices[0], episode_indices[-1] + 1)
    ):
        problems.append(
            _problem("Candidate needs two to four consecutive episodes", "missing_context")
        )
    if len({anchor.episode_id for anchor in cited_events}) < 2:
        problems.append(
            _problem("At least two episodes need retained event evidence", "missing_context")
        )

    def retained(anchor: StoryAnchor) -> bool:
        source = sources.get(anchor.episode_id)
        if source is None or source.episode.asset.sha256 != anchor.source_hash:
            return False
        event = next(
            (event for event in source.evidence.events.events if event.event_id == anchor.event_id),
            None,
        )
        return event is not None and _covered(
            event.start_ms, event.end_ms, tuple(by_episode.get(anchor.episode_id, ()))
        )

    mandatory = set(arc.event_refs if arc is not None else ())
    for link in graph.event_links:
        if not link.uncertain:
            mandatory.update((link.from_event, link.to_event))

    def prerequisite_retained(anchor: StoryAnchor, seen: frozenset[StoryAnchor]) -> bool:
        if retained(anchor):
            return True
        if anchor in mandatory or anchor in seen:
            return False
        source = sources.get(anchor.episode_id)
        if source is None or source.episode.asset.sha256 != anchor.source_hash:
            return False
        event = next((item for item in source.evidence.events.events
                      if item.event_id == anchor.event_id), None)
        if event is None or not _optional_visual_transition(event, source.evidence):
            return False
        return all(
            prerequisite_retained(anchor.model_copy(update={"event_id": prior}), seen | {anchor})
            for prior in event.prerequisite_event_ids
        )

    if arc is not None:
        if not (
            arc.event_refs.index(arc.opening_event)
            < arc.event_refs.index(arc.highlight_event)
            < arc.event_refs.index(arc.ending_event)
        ):
            problems.append(
                _problem("Arc highlight must follow opening and precede ending", "missing_context")
            )
        if not all(
            retained(anchor)
            for anchor in (arc.opening_event, arc.highlight_event, arc.ending_event)
        ):
            problems.append(
                _problem(
                    "Opening, highlight or ending event is not fully retained", "missing_context"
                )
            )
        if len([anchor for anchor in arc.event_refs if retained(anchor)]) < 4:
            problems.append(
                _problem("Arc needs opening, two advances and ending", "missing_context")
            )
        ending_source = sources.get(arc.ending_event.episode_id)
        ending = (
            next(
                (
                    event
                    for event in ending_source.evidence.events.events
                    if event.event_id == arc.ending_event.event_id
                ),
                None,
            )
            if ending_source
            else None
        )
        if ending is None or not ending.unresolved_question:
            problems.append(
                _problem("Ending has no source-supported unresolved question", "missing_context")
            )
        allowed = _arc_with_prerequisites(arc.event_refs, evidence, graph)
        prefix = _contextual_prefix(segments, arc.opening_event)
        if prefix is not None:
            for event in sources[prefix.episode_id].evidence.events.events:
                if prefix.start_ms <= event.start_ms < event.end_ms <= prefix.end_ms:
                    allowed.add(StoryAnchor(episode_id=prefix.episode_id,
                                            source_hash=prefix.source_hash, event_id=event.event_id))
        if cited_events - allowed:
            problems.append(
                _problem("Candidate adds an event outside its chosen arc", "missing_context")
            )

    for source in sources.values():
        for event in source.evidence.events.events:
            anchor = StoryAnchor(
                episode_id=source.episode.episode_id,
                source_hash=source.episode.asset.sha256,
                event_id=event.event_id,
            )
            if not retained(anchor):
                continue
            if event.dialogue_grounding in {"conflicted", "unverified"}:
                problems.append(
                    _problem(
                        f"Retained event {event.event_id} has conflicted or unverified dialogue",
                        "uncertainty",
                    )
                )
            for prior_id in event.prerequisite_event_ids:
                prior = anchor.model_copy(update={"event_id": prior_id})
                if not prerequisite_retained(prior, frozenset()):
                    problems.append(
                        _problem(f"Missing same-episode prerequisite {prior_id}", "missing_context")
                    )
    for link in graph.event_links:
        if (
            link.kind == "prerequisite"
            and not link.uncertain
            and retained(link.from_event)
            and not retained(link.to_event)
        ):
            problems.append(_problem("Missing cross-episode prerequisite", "missing_context"))
    for left, right in pairwise(episode_indices):
        left_id = next(
            source.episode.episode_id
            for source in sources.values()
            if source.episode.episode_index == left
        )
        right_id = next(
            source.episode.episode_id
            for source in sources.values()
            if source.episode.episode_index == right
        )
        if not any(
            not link.uncertain
            and {link.from_event.episode_id, link.to_event.episode_id} == {left_id, right_id}
            and retained(link.from_event)
            and retained(link.to_event)
            for link in graph.event_links
        ):
            problems.append(
                _problem("Cross-episode transition lacks a supported story link", "missing_context")
            )

    scores = item.quality.scores
    for dimension in _DIMENSIONS:
        if getattr(scores, dimension) < getattr(policy.minimum_scores, dimension):
            problems.append(_problem(f"{dimension} is below policy minimum", "uncertainty"))
        support = [entry for entry in item.quality.evidence if entry.dimension == dimension]
        if not support or all(entry.uncertain or not entry.locations for entry in support):
            problems.append(_problem(f"{dimension} lacks confident source evidence", "uncertainty"))
        for entry in support:
            for location in entry.locations:
                source = sources.get(location.episode_id)
                found = (
                    _evidence_index(source.evidence).get(location.evidence_id)
                    if source and source.episode.asset.sha256 == location.source_hash
                    else None
                )
                if (
                    found is None
                    or found[0] != location.kind
                    or not (found[1] <= location.start_ms < location.end_ms <= found[2])
                    or not _covered(
                        location.start_ms,
                        location.end_ms,
                        tuple(by_episode.get(location.episode_id, ())),
                    )
                ):
                    problems.append(
                        _problem(f"{dimension} cites unretained or invalid evidence", "uncertainty")
                    )
    return tuple(problems)


def _sort_key(candidate: BundleClipCandidate) -> tuple[int, ...]:
    scores = candidate.quality.scores
    return (
        -scores.opening_hook,
        -scores.highlight,
        -scores.ending_suspense,
        -scores.comprehensibility,
        -scores.conflict_progression,
        -scores.continuity,
        len(candidate.segments),
    )


async def propose_bundle_candidates(
    evidence: BundleEvidence,
    graph: StoryGraph,
    policy: BundleClipPolicy,
    backend: MultimodalBackend,
    profile: ModelProfile,
    context: CallContext,
    repair: BundleRepairInstruction | None = None,
) -> BundleCandidateBatch:
    """Make one configured model call, then validate each proposed EDL locally."""
    capability = MODEL_CAPABILITIES.get(profile.model)
    if (
        context.role != "edit_planning"
        or capability is None
        or "edit_planning" not in capability.roles
    ):
        raise ValueError("edit_planning requires a capable configured model profile")
    if graph.bundle_hash != evidence.bundle.bundle_hash:
        raise ValueError("Story graph does not belong to input bundle")
    if repair is not None and repair.bundle_hash != evidence.bundle.bundle_hash:
        raise ValueError("Repair does not belong to input bundle")
    from auto_clip.editing.validation import (
        suggest_adjacent_windows,
        suggest_context_prelude,
        suggest_cutaway_free_window,
    )

    suggestions = suggest_adjacent_windows(evidence, policy) if repair is None else []
    preludes = [suggest_context_prelude(evidence, policy, option) for option in suggestions]
    suggestions = [option for option in preludes if option is not None] + suggestions
    trimmed = [suggest_cutaway_free_window(evidence, policy, option) for option in suggestions]
    locked, windows = _lock_windows(evidence, graph, [option for option in trimmed if option is not None])
    if not locked:
        locked, windows = _lock_windows(evidence, graph, suggestions)
    prompt_name = "repair_bundle.md" if repair else "plan_windows.md" if locked else "plan_bundle.md"
    prompt = (_PROMPTS / prompt_name).read_text(
        encoding="utf-8"
    )
    request = ModelRequest(
        role="edit_planning",
        prompt=prompt,
        media=() if locked else tuple(
            frame.media
            for entry in evidence.items
            for frame in entry.evidence.boundaries.keyframes[:2]
        ),
        payload={"schema_version": "2", "windows": windows,
                 "minimum_scores": policy.minimum_scores.model_dump()} if locked else {
            "schema_version": "2",
            "bundle_hash": evidence.bundle.bundle_hash,
            "episodes": [
                {
                    "episode_id": entry.episode.episode_id,
                    "episode_index": entry.episode.episode_index,
                    "source_hash": entry.evidence.source_hash,
                    # Exact frame ticks are used locally for snapping, not by the model.
                    "evidence": entry.evidence.model_dump(mode="json", exclude={"timeline"}),
                }
                for entry in evidence.items
            ],
            "story_graph": graph.model_dump(mode="json"),
            "adjacent_windows": suggestions,
            "policy": policy.model_dump(mode="json"),
            "repair": repair.model_dump(mode="json") if repair else None,
        },
        output_schema=_schema(_WindowResponse if locked else _PlanningResponse),
    )
    result = await backend.generate(request, profile, context)
    try:
        raw = json.loads(result.data) if isinstance(result.data, str) else result.data
        if not isinstance(raw, Mapping):
            raise TypeError
        response = (_WindowResponse if locked else _PlanningResponse).model_validate(raw)
    except (TypeError, ValueError, ValidationError, json.JSONDecodeError):
        raise ProviderError(
            "Planning model returned malformed v2 output",
            code="invalid_model_output",
            stage="edit_planning",
        ) from None
    if not response.candidates and not response.empty_reason:
        raise ProviderError(
            "Planning model returned neither candidates nor a reason",
            code="invalid_model_output",
            stage="edit_planning",
        )

    accepted: list[BundleClipCandidate] = []
    rejected: list[BundleCandidateRejection] = []
    if isinstance(response, _WindowResponse):
        proposals, rejected = _compile_grades(response, locked, evidence.bundle.bundle_hash)
    else:
        proposals = response.candidates
    seen: set[str] = set()
    for proposed in proposals:
        item = _bound_quality_evidence(proposed, evidence)
        problems = list(_valid_candidate(item, evidence, graph, policy, repair))
        if item.candidate_id in seen:
            problems.append(_problem("Duplicate candidate ID", "technical"))
        seen.add(item.candidate_id)
        if problems:
            rejected.append(
                BundleCandidateRejection(candidate_id=item.candidate_id, reasons=tuple(problems))
            )
        else:
            accepted.append(BundleClipCandidate.model_validate(item.model_dump() | {"rank": 1}))
    accepted.sort(key=_sort_key)
    ranked = tuple(
        item.model_copy(update={"rank": n})
        for n, item in enumerate(accepted[: policy.max_candidates], 1)
    )
    for item in accepted[policy.max_candidates :]:
        rejected.append(
            BundleCandidateRejection(
                candidate_id=item.candidate_id,
                reasons=(_problem("Candidate exceeds max_candidates", "technical"),),
            )
        )
    return BundleCandidateBatch(
        candidates=ranked,
        rejected=tuple(rejected),
        empty_reason=(
            "All candidates failed planning constraints" if rejected else response.empty_reason
        )
        if not ranked
        else None,
    )
