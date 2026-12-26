"""Choose one bounded recovery route after a failed cold-viewer review."""

from __future__ import annotations

from auto_clip.models import (
    BundleQualityReport,
    BundleRecoveryAction,
    BundleRecoveryOptions,
    BundleRepairInstruction,
    BundleSourceSegment,
    RecoveryBudget,
)

_REPAIRABLE = frozenset({"boundary", "missing_context", "unclear_reference", "discontinuity"})


def _repair_instruction(
    report: BundleQualityReport, options: BundleRecoveryOptions
) -> BundleRepairInstruction | None:
    causes = [defect for defect in report.defects if defect.category != "score_gate"]
    if not causes or any(defect.category not in _REPAIRABLE for defect in causes):
        return None
    targeted = [defect for defect in causes if defect.interval is not None]
    if not targeted or any(defect.time_axis != "output" for defect in targeted):
        return None
    indices = tuple(
        index
        for index, segment in enumerate(options.clip.render_map.segments)
        if any(
            defect.interval.start_ms < segment.output_end_ms
            and segment.output_start_ms < defect.interval.end_ms
            for defect in targeted
        )
    )
    if not indices:
        return None
    allowed: list[BundleSourceSegment] = []
    for index in indices:
        original = options.current_candidate.segments[index]
        ranges = [
            item
            for item in options.allowed_source_ranges
            if item.episode_id == original.episode_id
            and item.source_hash == original.source_hash
            and item.start_ms <= original.start_ms
            and original.end_ms <= item.end_ms
        ]
        if not ranges:
            return None
        allowed.extend(ranges)
    return BundleRepairInstruction(
        candidate_id=options.current_candidate.candidate_id,
        bundle_hash=options.current_candidate.bundle_hash,
        defects=report.defects,
        allowed_source_ranges=tuple(allowed),
        version=options.current_candidate.version + 1,
        base_candidate=options.current_candidate,
        editable_segment_indices=indices,
    )


def choose_bundle_recovery(
    report: BundleQualityReport,
    remaining: BundleRecoveryOptions,
    budget: RecoveryBudget,
) -> BundleRecoveryAction:
    """Prefer a localized repair; otherwise switch once or stop with a content status."""
    if (
        report.bundle_hash != remaining.clip.bundle_hash
        or report.candidate_id != remaining.clip.candidate_id
    ):
        raise ValueError("review report and recovery clip belong to different bundle or candidate")
    if report.verdict == "pass":
        raise ValueError("recovery requires a failed or uncertain content review")

    def stop(reason: str) -> BundleRecoveryAction:
        return BundleRecoveryAction(
            action="stop", reason=reason, terminal_status="no_suitable_clip"
        )

    if remaining.clip.render_attempt != 1 or budget.remaining_recovery_rounds == 0:
        return stop("Content review failed after the allowed recovery round")
    if budget.remaining_renders == 0 or budget.remaining_review_calls == 0:
        return stop("Content review failed and recovery budget is unavailable")
    if budget.remaining_planning_calls > 0:
        repair = _repair_instruction(report, remaining)
        if repair is not None:
            return BundleRecoveryAction(
                action="repair", reason="Repair localized content defect", repair=repair
            )
    if remaining.alternatives:
        candidate = min(remaining.alternatives, key=lambda item: item.rank)
        return BundleRecoveryAction(
            action="next_candidate",
            reason="Try the next already validated story candidate",
            candidate_id=candidate.candidate_id,
        )
    return stop("No eligible repair or alternative candidate remains")
