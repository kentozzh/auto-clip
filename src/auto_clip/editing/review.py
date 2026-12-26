"""Fresh-context semantic review of the rendered multi-episode clip only."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from auto_clip.config import MODEL_CAPABILITIES, ModelProfile
from auto_clip.models import (
    BundleClipPolicy,
    BundleProblem,
    BundleQualityReport,
    BundleRenderedClip,
    BundleReviewChecks,
    BundleReviewEvidence,
    DomainModel,
    MsInterval,
    QualityScores,
    TechnicalReport,
)
from auto_clip.providers.base import CallContext, ModelRequest, MultimodalBackend, ProviderError

PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "review.md"
_DIMENSIONS = tuple(QualityScores.model_fields)


class _Finding(DomainModel):
    category: Literal[
        "boundary",
        "missing_context",
        "unclear_reference",
        "discontinuity",
        "narrative_direction",
        "uncertainty",
    ]
    message: str = Field(min_length=1)
    interval: MsInterval | None = None
    uncertain: bool = False


class _ReviewResponse(DomainModel):
    schema_version: Literal["2"]
    scores: QualityScores
    evidence: tuple[BundleReviewEvidence, ...]
    checks: BundleReviewChecks
    findings: tuple[_Finding, ...]


def _schema(duration_ms: int) -> dict[str, Any]:
    schema = deepcopy(_ReviewResponse.model_json_schema())

    def prune(value: Any) -> None:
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
    interval = schema["$defs"]["MsInterval"]["properties"]
    interval["start_ms"]["maximum"] = duration_ms - 1
    interval["end_ms"]["maximum"] = duration_ms
    return schema


def _problem(
    message: str, *, category: str, interval: MsInterval | None = None, uncertain: bool = False
) -> BundleProblem:
    return BundleProblem(
        code="narrative_uncertain" if uncertain else "candidate_invalid",
        stage="clip_review",
        message=message,
        category=category,
        time_axis="output" if interval else "none",
        interval=interval,
    )


async def review_bundle_clip(
    clip: BundleRenderedClip,
    technical: TechnicalReport,
    policy: BundleClipPolicy,
    backend: MultimodalBackend,
    profile: ModelProfile,
    context: CallContext,
) -> BundleQualityReport:
    """Ask a new model context to judge the clip, then apply local hard gates."""
    capability = MODEL_CAPABILITIES.get(profile.model)
    if context.role != "clip_review" or capability is None or "clip_review" not in capability.roles:
        raise ValueError("clip_review requires a capable configured model profile")
    if technical.verdict != "pass":
        raise ValueError("technical review must pass before cold-viewer review")
    planned = clip.render_map.segments[-1].output_end_ms
    if (
        clip.duration_ms != planned
        or not policy.min_duration_ms <= clip.duration_ms <= policy.hard_max_duration_ms
        or abs(
            technical.video_presentation.end_ms - technical.video_presentation.start_ms - planned
        )
        > 100
        or technical.audio_presentation is None
        or abs(
            technical.audio_presentation.end_ms - technical.audio_presentation.start_ms - planned
        )
        > 100
    ):
        raise ValueError("technical report and rendered clip duration disagree")
    if datetime.now(UTC) >= context.deadline_at:
        raise ProviderError(
            "Review deadline exceeded", code="job_deadline_exceeded", stage="clip_review"
        )
    request = ModelRequest(
        role="clip_review",
        prompt=PROMPT.read_text(encoding="utf-8"),
        media=(clip.media,),
        payload={
            "schema_version": "2",
            "duration_ms": clip.duration_ms,
            "minimum_scores": policy.minimum_scores.model_dump(),
            "edit_joins_ms": [part.output_end_ms for part in clip.render_map.segments[:-1]],
            "joins_between_inputs_ms": [
                left.output_end_ms for left, right in pairwise(clip.render_map.segments)
                if left.episode_id != right.episode_id
            ],
        },
        output_schema=_schema(clip.duration_ms),
    )
    result = await backend.generate(request, profile, context)
    try:
        raw = json.loads(result.data) if isinstance(result.data, str) else result.data
        if not isinstance(raw, Mapping):
            raise TypeError
        response = _ReviewResponse.model_validate(raw)
        intervals = (
            interval for evidence in response.evidence for interval in evidence.output_intervals
        )
        for interval in (*intervals, *(finding.interval for finding in response.findings)):
            if interval is not None and interval.end_ms > clip.duration_ms:
                raise ValueError
    except (TypeError, ValueError, ValidationError, json.JSONDecodeError):
        raise ProviderError(
            "Review model returned malformed v2 output",
            code="invalid_model_output",
            stage="clip_review",
        ) from None

    defects = [
        _problem(
            finding.message,
            category=finding.category,
            interval=finding.interval,
            uncertain=finding.uncertain,
        )
        for finding in response.findings
    ]
    minimum = policy.minimum_scores
    for name in _DIMENSIONS:
        if getattr(response.scores, name) < getattr(minimum, name):
            defects.append(_problem(f"{name} is below its minimum score", category="score_gate"))
        support = [item for item in response.evidence if item.dimension == name]
        if not support or not any(item.output_intervals and not item.uncertain for item in support):
            defects.append(
                _problem(
                    f"{name} lacks certain output evidence", category="uncertainty", uncertain=True
                )
            )
        if any(item.uncertain for item in support):
            defects.append(
                _problem(f"{name} remains uncertain", category="uncertainty", uncertain=True)
            )
    for name, value in response.checks.model_dump().items():
        if value != "pass":
            category = (
                "boundary"
                if name == "dialogue_complete"
                else "discontinuity"
                if name == "cross_episode_continuity"
                else "narrative_direction"
                if name in {"story_progression", "highlight_present", "ending_unresolved"}
                else "missing_context"
            )
            defects.append(
                _problem(f"{name} is {value}", category=category, uncertain=value == "uncertain")
            )
    verdict = (
        "fail"
        if any(item.code == "candidate_invalid" for item in defects)
        else ("uncertain" if defects else "pass")
    )
    return BundleQualityReport(
        candidate_id=clip.candidate_id,
        bundle_hash=clip.bundle_hash,
        verdict=verdict,
        scores=response.scores,
        evidence=response.evidence,
        checks=response.checks,
        defects=tuple(defects),
    )
