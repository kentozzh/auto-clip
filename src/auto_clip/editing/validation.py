"""Validate and frame-align multi-source edits without losing causal context."""

from __future__ import annotations

from fractions import Fraction
from itertools import pairwise

from auto_clip.editing.bundle_planning import _ModelCandidate, _valid_candidate
from auto_clip.editing.planning import _optional_visual_transition, _source_end
from auto_clip.media.timeline import ceil_ms, floor_ms, fraction, rational
from auto_clip.models import (
    BundleCandidateBatch,
    BundleCandidateRejection,
    BundleClipPolicy,
    BundleEvidence,
    BundleProblem,
    BundleRenderMap,
    BundleRenderSegment,
    BundleSourceSegment,
    BundleValidatedPlan,
    BundleValidationBatch,
    EpisodeEvidence,
    EpisodeEvidenceItem,
    StoryGraph,
)

_ESTIMATED_EVENT_EDGE_TOLERANCE = Fraction(1, 50)


def _problem(message: str, category: str = "boundary") -> BundleProblem:
    return BundleProblem(
        code="candidate_invalid", stage="validation", message=message, category=category
    )


def _frame_boundaries(evidence: EpisodeEvidence) -> tuple[tuple[Fraction, Fraction], ...]:
    """Return (common-axis seconds, native video PTS ticks) at observed cut points."""
    if not evidence.timeline.streams or not evidence.boundaries.shots:
        raise ValueError("No video timeline and shot boundaries for precise cuts")
    video = evidence.timeline.streams[0]
    base = fraction(video.original_time_base)
    origin = fraction(evidence.timeline.common_origin)
    observed = {fraction(point.original_pts) for point in video.points}
    observed.update(fraction(shot.pts.end_pts) for shot in evidence.boundaries.shots)
    points = tuple(sorted((pts * base - origin, pts) for pts in observed))
    if not points or points[0][0] < 0 or any(a[0] >= b[0] for a, b in pairwise(points)):
        raise ValueError("Video PTS boundaries are missing, negative or nonmonotonic")
    return points


def _protected_intervals(evidence: EpisodeEvidence) -> tuple[tuple[int, int, Fraction], ...]:
    measured = tuple(
        (entry.start_ms, entry.end_ms, Fraction(0))
        for entries in (
            evidence.transcript.words,
            evidence.transcript.utterances,
            evidence.boundaries.speech_regions,
        )
        for entry in entries
    )
    estimated = tuple(
        (entry.start_ms, entry.end_ms, _ESTIMATED_EVENT_EDGE_TOLERANCE)
        for entry in evidence.events.events
    )
    return measured + estimated


def _align_segment(
    segment: BundleSourceSegment, evidence: EpisodeEvidence
) -> tuple[BundleSourceSegment, Fraction, Fraction, Fraction]:
    boundaries = _frame_boundaries(evidence)
    protected = _protected_intervals(evidence)
    first_seconds, last_seconds = boundaries[0][0], boundaries[-1][0]
    first_ms, last_ms = floor_ms(first_seconds), ceil_ms(last_seconds)
    start_target = Fraction(segment.start_ms, 1000)
    end_target = Fraction(segment.end_ms, 1000)
    for _ in range(len(protected) + 2):
        if start_target < Fraction(first_ms, 1000) or end_target > Fraction(last_ms, 1000):
            raise ValueError("Cut lies outside observed video PTS boundaries")
        before = [point for point in boundaries if point[0] <= max(start_target, first_seconds)]
        after = [point for point in boundaries if point[0] >= min(end_target, last_seconds)]
        if not before or not after:
            raise ValueError("Cut lies outside observed video PTS boundaries")
        start_seconds, start_pts = before[-1]
        end_seconds, end_pts = after[0]
        needs_more = False
        for left, right, tolerance in protected:
            left_seconds, right_seconds = Fraction(left, 1000), Fraction(right, 1000)
            if left_seconds + tolerance < start_seconds < right_seconds - tolerance and not (
                start_seconds == first_seconds and left == first_ms
            ):
                start_target = min(start_target, left_seconds)
                needs_more = True
            if left_seconds + tolerance < end_seconds < right_seconds - tolerance and not (
                end_seconds == last_seconds and right == last_ms
            ):
                end_target = max(end_target, right_seconds)
                needs_more = True
        if not needs_more:
            break
    else:
        raise ValueError("Cut boundary cannot be made safe")
    start, end = floor_ms(start_seconds), ceil_ms(end_seconds)
    if end <= start:
        raise ValueError("Aligned segment has no displayed video")
    if evidence.source_duration_ms is not None and end > evidence.source_duration_ms + 1:
        raise ValueError("Aligned cut extends beyond episode duration")
    return (
        segment.model_copy(update={"start_ms": start, "end_ms": end}),
        start_pts,
        end_pts,
        fraction(evidence.timeline.streams[0].original_time_base),
    )


def suggest_adjacent_windows(evidence: BundleEvidence, policy: BundleClipPolicy) -> list[dict]:
    """Supply measured, dialogue-safe timing options. Narrative validation still follows."""
    suggestions = []

    def window(item: EpisodeEvidenceItem, start: int, end: int, event_id: str):
        try:
            planned = BundleSourceSegment(
                episode_id=item.episode.episode_id,
                source_hash=item.episode.asset.sha256,
                start_ms=start,
                end_ms=end,
                evidence_ids=(event_id,),
            )
            aligned, *_ = _align_segment(planned, item.evidence)
        except ValueError:
            return None
        return planned, aligned.end_ms - aligned.start_ms

    for left, right in pairwise(evidence.items):
        if right.episode.episode_index != left.episode.episode_index + 1:
            continue
        if not left.evidence.boundaries.shots or not right.evidence.boundaries.shots:
            continue
        left_end = _source_end(left.evidence)
        right_start = right.evidence.boundaries.shots[0].start_ms
        openings = [
            (event, window(left, event.start_ms, left_end, event.event_id))
            for event in left.evidence.events.events
            if event.dialogue_grounding in {"none", "supported"}
        ]
        endings = [
            (event, window(right, right_start, event.end_ms, event.event_id))
            for event in reversed(right.evidence.events.events)
            if event.unresolved_question and event.dialogue_grounding in {"none", "supported"}
        ]
        for ending, last in endings:
            for opening, first in openings:
                if first is None or last is None:
                    continue
                duration = first[1] + last[1]
                if not policy.min_duration_ms <= duration <= policy.max_duration_ms:
                    continue
                first_segment, last_segment = first[0], last[0]
                suggestions.append({
                    "opening_event": {
                        "episode_id": first_segment.episode_id,
                        "source_hash": first_segment.source_hash,
                        "event_id": opening.event_id,
                    },
                    "ending_event": {
                        "episode_id": last_segment.episode_id,
                        "source_hash": last_segment.source_hash,
                        "event_id": ending.event_id,
                    },
                    "segments": [seg.model_dump(mode="json")
                                 for seg in (first_segment, last_segment)],
                    "duration_ms": duration,
                })
    return suggestions[:12]


def suggest_context_prelude(
    evidence: BundleEvidence, policy: BundleClipPolicy, window: dict
) -> dict | None:
    """Look for a short, speech-safe setup before the window's retained action."""
    if policy.max_segments < 3:
        return None
    first = BundleSourceSegment.model_validate(window["segments"][0])
    source = next(item.evidence for item in evidence.items if item.episode.episode_id == first.episode_id)
    allowance = min(25000, policy.max_duration_ms - window["duration_ms"])
    if allowance <= 0 or not source.transcript.utterances:
        return None
    points = _frame_boundaries(source)
    start = floor_ms(points[0][0])
    ends = {event.end_ms for event in source.events.events
            if start < event.end_ms < first.start_ms - 300}
    cuts = {floor_ms(timestamp) for timestamp, _ in points
            if any(0 <= target - timestamp * 1000 <= 20 for target in ends)}
    for end in sorted(cuts, reverse=True):
        prefix = first.model_copy(update={"start_ms": start, "end_ms": end})
        try:
            aligned, *_ = _align_segment(prefix, source)
        except ValueError:
            continue
        prefix_ms = aligned.end_ms - aligned.start_ms
        if not 0 < prefix_ms <= allowance or aligned.end_ms >= first.start_ms:
            continue
        audible = [part for part in source.transcript.utterances
                   if start <= part.start_ms < part.end_ms <= end]
        if not audible or not any(start <= e.start_ms < e.end_ms <= end for e in source.events.events):
            continue
        return window | {
            "segments": [prefix.model_dump(mode="json"), *window["segments"]],
            "duration_ms": window["duration_ms"] + prefix_ms,
            "has_prelude": True,
        }
    return None


def suggest_cutaway_free_window(
    evidence: BundleEvidence, policy: BundleClipPolicy, window: dict
) -> dict | None:
    """Offer one source-grounded split that removes a silent, optional transition."""
    parts = window["segments"]
    if len(parts) >= policy.max_segments:
        return None
    sources = {item.episode.episode_id: item.evidence for item in evidence.items}
    for index, raw in enumerate(parts):
        segment = BundleSourceSegment.model_validate(raw)
        source = sources[segment.episode_id]
        for event in source.events.events:
            if not (
                segment.start_ms < event.start_ms < event.end_ms < segment.end_ms
                and _optional_visual_transition(event, source)
            ):
                continue
            left_end = max(
                (s.start_ms for s in source.boundaries.shots if s.start_ms <= event.start_ms),
                default=segment.start_ms,
            )
            right_start = min(
                (s.end_ms for s in source.boundaries.shots if s.end_ms >= event.end_ms),
                default=segment.end_ms,
            )
            if not segment.start_ms < left_end < right_start < segment.end_ms:
                continue
            before = segment.model_copy(update={"end_ms": left_end})
            after = segment.model_copy(update={"start_ms": right_start})
            try:
                whole, *_ = _align_segment(segment, source)
                left, *_ = _align_segment(before, source)
                right, *_ = _align_segment(after, source)
            except ValueError:
                continue
            if left.end_ms > event.start_ms or right.start_ms < event.end_ms:
                continue
            duration = window["duration_ms"] - (right.start_ms - left.end_ms)
            if (
                left.start_ms != whole.start_ms or right.end_ms != whole.end_ms
                or not policy.min_duration_ms <= duration <= policy.max_duration_ms
            ):
                continue
            return window | {
                "segments": [*parts[:index], before.model_dump(mode="json"),
                             after.model_dump(mode="json"), *parts[index + 1:]],
                "duration_ms": duration,
                "removed_cutaway": True,
            }
    return None


def validate_bundle_candidates(
    batch: BundleCandidateBatch,
    evidence: BundleEvidence,
    graph: StoryGraph,
    policy: BundleClipPolicy,
) -> BundleValidationBatch:
    """Recheck untrusted candidates, protect expression boundaries, and map real PTS."""
    sources = {item.episode.episode_id: item for item in evidence.items}
    valid: list[BundleValidatedPlan] = []
    rejected: list[BundleCandidateRejection] = list(batch.rejected)
    for candidate in batch.candidates:
        problems: list[BundleProblem] = []
        aligned: list[BundleSourceSegment] = []
        pts: list[tuple[Fraction, Fraction, Fraction]] = []
        for segment in candidate.segments:
            source = sources.get(segment.episode_id)
            if source is None or source.episode.asset.sha256 != segment.source_hash:
                problems.append(
                    _problem("Segment source episode or hash differs from input", "technical")
                )
                continue
            try:
                adjusted, start_pts, end_pts, base = _align_segment(segment, source.evidence)
            except ValueError as exc:
                problems.append(_problem(str(exc)))
                continue
            aligned.append(adjusted)
            pts.append((start_pts, end_pts, base))
        if len(aligned) != len(candidate.segments):
            rejected.append(
                BundleCandidateRejection(
                    candidate_id=candidate.candidate_id, reasons=tuple(problems)
                )
            )
            continue
        duration = sum(item.end_ms - item.start_ms for item in aligned)
        if not policy.min_duration_ms <= duration <= policy.hard_max_duration_ms:
            problems.append(_problem("Aligned duration must be 120000–180000 ms"))
        checked = _ModelCandidate.model_validate(
            candidate.model_dump(exclude={"rank"}) | {"segments": tuple(aligned)}
        )
        problems.extend(
            _valid_candidate(
                checked,
                evidence,
                graph,
                policy,
                None,
                max_duration_ms=policy.hard_max_duration_ms,
                allow_existing_version=True,
            )
        )
        if problems:
            rejected.append(
                BundleCandidateRejection(
                    candidate_id=candidate.candidate_id, reasons=tuple(problems)
                )
            )
            continue
        mapped: list[BundleRenderSegment] = []
        cursor = 0
        for segment, (start_pts, end_pts, base) in zip(aligned, pts, strict=True):
            source = sources[segment.episode_id]
            length = segment.end_ms - segment.start_ms
            mapped.append(
                BundleRenderSegment(
                    episode_id=segment.episode_id,
                    episode_index=source.episode.episode_index,
                    source_hash=segment.source_hash,
                    source_start_ms=segment.start_ms,
                    source_end_ms=segment.end_ms,
                    source_start_pts=rational(start_pts),
                    source_end_pts=rational(end_pts),
                    source_time_base=rational(base),
                    output_start_ms=cursor,
                    output_end_ms=cursor + length,
                )
            )
            cursor += length
        try:
            render_map = BundleRenderMap(segments=tuple(mapped))
            valid.append(
                BundleValidatedPlan(
                    candidate_id=candidate.candidate_id,
                    bundle_hash=candidate.bundle_hash,
                    segments=tuple(aligned),
                    render_map=render_map,
                    version=candidate.version,
                )
            )
        except ValueError as exc:
            rejected.append(
                BundleCandidateRejection(
                    candidate_id=candidate.candidate_id, reasons=(_problem(str(exc)),)
                )
            )
    return BundleValidationBatch(valid=tuple(valid), rejected=tuple(rejected))
