"""One-call, evidence-grounded episode clip planning and targeted repair."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from auto_clip.config import ModelProfile
from auto_clip.models import (
    BundleCandidateBatch,
    BundleClipPolicy,
    BundleEvidence,
    BundleRepairInstruction,
    CandidateBatch,
    CandidateRejection,
    ClipCandidate,
    ClipPolicy,
    EpisodeEvent,
    EpisodeEvidence,
    Problem,
    QualityAssessment,
    RepairInstruction,
    Sha256,
    SourceSegment,
    StoryGraph,
)
from auto_clip.providers.base import CallContext, ModelRequest, MultimodalBackend, ProviderError

SCHEMA_VERSION = "1"
_PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
_DIMENSIONS = (
    "opening_hook",
    "comprehensibility",
    "conflict_progression",
    "highlight",
    "ending_suspense",
    "continuity",
)
_SOURCE_ANCHORS = frozenset({"word", "utterance", "shot", "keyframe"})


class _ModelCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(min_length=1)
    source_hash: Sha256
    segments: tuple[SourceSegment, ...] = Field(min_length=1)
    quality: QualityAssessment
    ranking_reason: str = Field(min_length=1)
    risks: tuple[str, ...] = ()
    version: int = Field(default=1, strict=True, ge=1)


class _PlanningResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1"]
    candidates: tuple[_ModelCandidate, ...] = Field(max_length=3)
    empty_reason: str | None


def _invalid_output(context: CallContext) -> ProviderError:
    return ProviderError(
        "Planning model returned malformed or incompatible structured output",
        code="invalid_model_output",
        stage=context.role,
    )


def _provider_schema() -> dict:
    """Send Gemini's schema subset; keep full Pydantic validation after generation."""
    schema = deepcopy(_PlanningResponse.model_json_schema())

    def prune(value: object) -> None:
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


def _source_end(evidence: EpisodeEvidence) -> int:
    # A probed container can outlast its video stream because audio continues.
    # A clip requires an observed video interval; words and events cannot extend it.
    video_observed = [
        *(shot.end_ms for shot in evidence.boundaries.shots),
        *(frame.time_ms + 1 for frame in evidence.boundaries.keyframes),
    ]
    video_end = max(video_observed, default=0)
    if evidence.source_duration_ms is not None:
        return min(video_end, evidence.source_duration_ms)
    return video_end


def _optional_visual_transition(event: EpisodeEvent, evidence: EpisodeEvidence) -> bool:
    """An explicitly marked cutaway may be omitted only with no dialogue or story beat."""
    if (
        "scene_transition" not in event.event_types
        or set(event.event_types) - {"scene_transition", "aftermath", "cutaway", "establishing_shot"}
        or event.character_ids or event.dialogue_claims or event.dialogue_grounding != "none"
        or event.goal or event.obstacle
        or event.opening_hook or event.highlight or event.unresolved_question
    ):
        return False
    return not any(
        part.start_ms < event.end_ms and event.start_ms < part.end_ms
        for track in (evidence.transcript.words, evidence.transcript.utterances,
                      evidence.boundaries.speech_regions)
        for part in track
    )


def _evidence_index(evidence: EpisodeEvidence) -> dict[str, tuple[str, int, int]]:
    index = {}
    for word in evidence.transcript.words:
        index[word.word_id] = ("word", word.start_ms, word.end_ms)
    for utterance in evidence.transcript.utterances:
        index[utterance.utterance_id] = ("utterance", utterance.start_ms, utterance.end_ms)
    for shot in evidence.boundaries.shots:
        index[shot.shot_id] = ("shot", shot.start_ms, shot.end_ms)
    for frame in evidence.boundaries.keyframes:
        index[frame.frame_id] = ("keyframe", frame.time_ms, frame.time_ms + 1)
    for event in evidence.events.events:
        index[event.event_id] = ("event", event.start_ms, event.end_ms)
    return index


def _overlaps(start: int, end: int, other_start: int, other_end: int) -> bool:
    return start < other_end and other_start < end


def _covered(start: int, end: int, segments: tuple[SourceSegment, ...]) -> bool:
    """Whether adjacent retained source intervals preserve an entire event."""
    cursor = start
    for segment in sorted(segments, key=lambda item: item.start_ms):
        if segment.start_ms <= cursor < segment.end_ms:
            cursor = segment.end_ms
            if cursor >= end:
                return True
    return False


def _problem(
    message: str, *, evidence_ids: tuple[str, ...] = (), category: str = "narrative_direction"
) -> Problem:
    return Problem(
        code="candidate_invalid",
        stage="edit_planning",
        message=message,
        evidence_ids=evidence_ids,
        category=category,
    )


def _candidate_problems(
    candidate: _ModelCandidate,
    evidence: EpisodeEvidence,
    policy: ClipPolicy,
    repair: RepairInstruction | None,
) -> tuple[Problem, ...]:
    problems: list[Problem] = []
    segments = candidate.segments
    source_end = _source_end(evidence)
    index = _evidence_index(evidence)
    events = {event.event_id: event for event in evidence.events.events}

    if candidate.source_hash != evidence.source_hash:
        problems.append(
            _problem("Candidate source_hash differs from this episode", category="technical")
        )
    if repair is not None:
        if candidate.candidate_id != repair.candidate_id:
            problems.append(
                _problem(
                    f"Repair targets {repair.candidate_id}; candidate ID cannot change",
                    category="technical",
                )
            )
        if candidate.version != repair.version:
            problems.append(
                _problem(
                    f"Repair version must be {repair.version}",
                    category="technical",
                )
            )
        if candidate.source_hash != repair.base_candidate.source_hash:
            problems.append(
                _problem(
                    "Repair source_hash differs from base candidate",
                    category="technical",
                )
            )
        base_segments = repair.base_candidate.segments
        if len(segments) != len(base_segments):
            problems.append(
                _problem(
                    "Repair must preserve the base candidate segment count",
                    category="boundary",
                )
            )
        editable = set(repair.editable_segment_indices)
        for position, (segment, base_segment) in enumerate(zip(segments, base_segments)):
            if position not in editable and segment != base_segment:
                problems.append(
                    _problem(
                        f"Repair changed non-editable segment {position}, including its references",
                        category="boundary",
                    )
                )
        for position, segment in enumerate(segments):
            if position not in editable:
                continue
            if not any(
                allowed.source_hash == evidence.source_hash
                and allowed.start_ms <= segment.start_ms
                and segment.end_ms <= allowed.end_ms
                for allowed in repair.allowed_source_ranges
            ):
                problems.append(
                    _problem(
                        f"Segment {segment.start_ms}-{segment.end_ms} is outside allowed repair "
                        "source ranges",
                        category="boundary",
                    )
                )
    elif candidate.version != 1:
        problems.append(_problem("Initial plan version must be 1", category="technical"))

    duration = sum(segment.end_ms - segment.start_ms for segment in segments)
    if duration > policy.max_duration_ms:
        problems.append(
            _problem(
                f"Retained duration {duration} exceeds max_duration_ms {policy.max_duration_ms}",
                category="boundary",
            )
        )
    if len(segments) > policy.max_segments:
        problems.append(
            _problem(
                f"Plan has {len(segments)} segments; max_segments is {policy.max_segments}",
                category="boundary",
            )
        )
    previous_end = 0
    for segment in segments:
        if segment.source_hash != evidence.source_hash:
            problems.append(
                _problem(
                    "Segment source_hash differs from this episode",
                    category="technical",
                )
            )
        if not source_end:
            problems.append(
                _problem(
                    "No video observation establishes usable source bounds",
                    category="boundary",
                )
            )
        elif segment.end_ms > source_end:
            problems.append(
                _problem(
                    f"Segment end {segment.end_ms} exceeds known source bound {source_end}",
                    category="boundary",
                )
            )
        if segment.start_ms < previous_end:
            problems.append(
                _problem(
                    f"Segment {segment.start_ms}-{segment.end_ms} breaks source order "
                    "or overlaps a prior segment",
                    category="boundary",
                )
            )
        previous_end = segment.end_ms
        anchor_found = False
        for evidence_id in segment.evidence_ids:
            location = index.get(evidence_id)
            if location is None:
                problems.append(
                    _problem(
                        f"Unknown evidence ID {evidence_id}",
                        evidence_ids=(evidence_id,),
                        category="technical",
                    )
                )
                continue
            kind, start, end = location
            if not _overlaps(segment.start_ms, segment.end_ms, start, end):
                problems.append(
                    _problem(
                        f"Evidence {evidence_id} does not overlap its source segment",
                        evidence_ids=(evidence_id,),
                        category="boundary",
                    )
                )
            elif kind in _SOURCE_ANCHORS:
                anchor_found = True
        if not anchor_found:
            problems.append(
                _problem(
                    f"Segment {segment.start_ms}-{segment.end_ms} needs a real "
                    "word, utterance, shot or keyframe source anchor",
                    category="uncertainty",
                )
            )

    referenced_events = {
        evidence_id
        for segment in segments
        for evidence_id in segment.evidence_ids
        if evidence_id in events
    }
    referenced_events.update(
        location.evidence_id
        for assessment in candidate.quality.evidence
        for location in assessment.locations
        if location.kind == "event" and location.evidence_id in events
    )
    referenced_events.update(
        event.event_id
        for event in events.values()
        if _covered(event.start_ms, event.end_ms, segments)
    )
    if not any(
        evidence_id in events for segment in segments for evidence_id in segment.evidence_ids
    ):
        problems.append(
            _problem(
                "Candidate must cite at least one dramatic event ID from this episode",
                category="missing_context",
            )
        )
    checked: set[str] = set()

    def check_prerequisites(event_id: str) -> None:
        if event_id in checked:
            return
        checked.add(event_id)
        event = events[event_id]
        if getattr(event, "dialogue_grounding", "none") in {"conflicted", "unverified"}:
            problems.append(
                _problem(
                    f"Event {event_id} has conflicted or unverified dialogue grounding",
                    evidence_ids=(event_id,),
                    category="uncertainty",
                )
            )
        for prerequisite_id in event.prerequisite_event_ids:
            prerequisite = events.get(prerequisite_id)
            if prerequisite is None:
                problems.append(
                    _problem(
                        f"Event {event_id} has unknown prerequisite {prerequisite_id}",
                        evidence_ids=(event_id, prerequisite_id),
                    )
                )
                continue
            if not _covered(prerequisite.start_ms, prerequisite.end_ms, segments):
                problems.append(
                    _problem(
                        f"Event {event_id} is missing prerequisite {prerequisite_id}",
                        evidence_ids=(event_id, prerequisite_id),
                        category="missing_context",
                    )
                )
            check_prerequisites(prerequisite_id)

    for event_id in referenced_events:
        check_prerequisites(event_id)

    scores = candidate.quality.scores.model_dump()
    minimum = policy.minimum_scores.model_dump()
    for dimension in _DIMENSIONS:
        if scores[dimension] < minimum[dimension]:
            problems.append(
                _problem(
                    f"{dimension} score {scores[dimension]} is below required {minimum[dimension]}",
                    category="narrative_direction",
                )
            )
        assessments = [item for item in candidate.quality.evidence if item.dimension == dimension]
        if not assessments or not any(item.locations for item in assessments):
            problems.append(
                _problem(
                    f"{dimension} lacks a source location and explanation",
                    category="uncertainty",
                )
            )
        if policy.reject_key_uncertainty and any(item.uncertain for item in assessments):
            problems.append(
                _problem(
                    f"{dimension} remains uncertain",
                    category="uncertainty",
                )
            )
        for item in assessments:
            for location in item.locations:
                indexed = index.get(location.evidence_id)
                if indexed is None or indexed[0] != location.kind:
                    problems.append(
                        _problem(
                            f"{dimension} cites unknown {location.kind} "
                            f"evidence {location.evidence_id}",
                            evidence_ids=(location.evidence_id,),
                            category="uncertainty",
                        )
                    )
                elif not (
                    indexed[1] <= location.start_ms
                    and location.end_ms <= indexed[2]
                    and any(
                        segment.start_ms <= location.start_ms and location.end_ms <= segment.end_ms
                        for segment in segments
                    )
                ):
                    problems.append(
                        _problem(
                            f"{dimension} evidence {location.evidence_id} location is outside "
                            "the source evidence or retained segment",
                            evidence_ids=(location.evidence_id,),
                            category="missing_context",
                        )
                    )
    return tuple(problems)


def _sort_key(candidate: ClipCandidate) -> tuple[int, ...]:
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


async def propose_candidates(
    evidence: EpisodeEvidence,
    policy: ClipPolicy,
    backend: MultimodalBackend,
    profile: ModelProfile,
    context: CallContext,
    repair: RepairInstruction | None = None,
) -> CandidateBatch:
    """Request once, then reject ungrounded plans locally with visible reasons."""
    if context.role != "edit_planning":
        raise ValueError("Planning requires an edit_planning call context")
    prompt_name = "repair.md" if repair is not None else "plan.md"
    prompt = (_PROMPT_DIR / prompt_name).read_text(encoding="utf-8")
    request = ModelRequest(
        role="edit_planning",
        prompt=prompt,
        media=tuple(frame.media for frame in evidence.boundaries.keyframes),
        payload={
            "schema_version": SCHEMA_VERSION,
            "source_hash": evidence.source_hash,
            "source_duration_ms": _source_end(evidence),
            "evidence": evidence.model_dump(mode="json"),
            "policy": policy.model_dump(mode="json"),
            "repair": repair.model_dump(mode="json") if repair is not None else None,
        },
        output_schema=_provider_schema(),
    )
    result = await backend.generate(request, profile, context)
    try:
        raw = json.loads(result.data) if isinstance(result.data, str) else result.data
        if not isinstance(raw, Mapping):
            raise TypeError
        response = _PlanningResponse.model_validate(raw)
    except (TypeError, ValueError, ValidationError, json.JSONDecodeError):
        raise _invalid_output(context) from None
    if not response.candidates and not response.empty_reason:
        raise _invalid_output(context)

    accepted: list[ClipCandidate] = []
    rejected: list[CandidateRejection] = []
    seen_ids: set[str] = set()
    for item in response.candidates:
        problems = list(_candidate_problems(item, evidence, policy, repair))
        if item.candidate_id in seen_ids:
            problems.append(
                _problem(
                    f"Duplicate candidate ID {item.candidate_id}",
                    category="technical",
                )
            )
        seen_ids.add(item.candidate_id)
        if problems:
            rejected.append(
                CandidateRejection(
                    candidate_id=item.candidate_id,
                    reasons=tuple(problems),
                )
            )
            continue
        accepted.append(ClipCandidate.model_validate(item.model_dump() | {"rank": 1}))

    accepted.sort(key=_sort_key)
    for excess in accepted[policy.max_candidates :]:
        rejected.append(
            CandidateRejection(
                candidate_id=excess.candidate_id,
                reasons=(
                    _problem(
                        f"Candidate exceeds policy.max_candidates {policy.max_candidates} "
                        "after quality ranking",
                        category="technical",
                    ),
                ),
            )
        )
    ranked = tuple(
        candidate.model_copy(update={"rank": rank})
        for rank, candidate in enumerate(accepted[: policy.max_candidates], start=1)
    )
    empty_reason = None
    if not ranked:
        empty_reason = (
            "All proposed candidates failed planning constraints"
            if rejected
            else response.empty_reason
        )
    return CandidateBatch(candidates=ranked, rejected=tuple(rejected), empty_reason=empty_reason)


async def propose_bundle_candidates(
    evidence: BundleEvidence,
    graph: StoryGraph,
    policy: BundleClipPolicy,
    backend: MultimodalBackend,
    profile: ModelProfile,
    context: CallContext,
    repair: BundleRepairInstruction | None = None,
) -> BundleCandidateBatch:
    """Public v2 entry point; keep the v1 planner and schema unchanged."""
    from auto_clip.editing.bundle_planning import propose_bundle_candidates as plan_bundle

    return await plan_bundle(evidence, graph, policy, backend, profile, context, repair)
