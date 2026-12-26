"""Cold-viewer review must gate the actual multi-episode output."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from auto_clip.config import ModelProfile
from auto_clip.models import (
    BundleClipCandidate,
    BundleClipPolicy,
    BundleRenderedClip,
    BundleRenderMap,
    BundleRenderSegment,
    BundleSourceSegment,
    MsInterval,
    QualityScores,
    RecoveryBudget,
    TechnicalReport,
)
from auto_clip.providers.base import CallContext, CallResult, ProviderError

HASH = "a" * 64
BUNDLE = "c" * 64
DIMENSIONS = (
    "opening_hook",
    "comprehensibility",
    "conflict_progression",
    "highlight",
    "ending_suspense",
    "continuity",
)


class Recorder:
    async def record(self, event):
        pass


class Backend:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.requests = []

    async def generate(self, request, profile, context):
        self.requests.append(request)
        if self.error:
            raise self.error
        return CallResult(data=self.response, configured_model=profile.model)


def fixture():
    from auto_clip.models import MediaRef

    mapping = BundleRenderMap(
        segments=tuple(
            BundleRenderSegment(
                episode_id=f"ep-{n}",
                episode_index=n,
                source_hash=HASH,
                source_start_ms=0,
                source_end_ms=65_000,
                source_start_pts={"numerator": 0, "denominator": 1},
                source_end_pts={"numerator": 65_000, "denominator": 1},
                source_time_base={"numerator": 1, "denominator": 1000},
                output_start_ms=(n - 1) * 65_000,
                output_end_ms=n * 65_000,
            )
            for n in (1, 2)
        )
    )
    clip = BundleRenderedClip(
        candidate_id="first",
        bundle_hash=BUNDLE,
        media=MediaRef(
            path=Path("rendered.mp4"), sha256="d" * 64, mime_type="video/mp4", kind="video"
        ),
        render_map=mapping,
        duration_ms=130_000,
        render_attempt=1,
    )
    candidate = BundleClipCandidate.model_validate(
        {
            "candidate_id": "first",
            "arc_id": "arc",
            "bundle_hash": BUNDLE,
            "segments": [
                {
                    "episode_id": f"ep-{n}",
                    "source_hash": HASH,
                    "start_ms": 0,
                    "end_ms": 65_000,
                    "evidence_ids": [f"event-{n}"],
                }
                for n in (1, 2)
            ],
            "quality": {
                "scores": QualityScores(
                    opening_hook=2,
                    comprehensibility=2,
                    conflict_progression=2,
                    highlight=2,
                    ending_suspense=2,
                    continuity=2,
                ).model_dump()
            },
            "rank": 1,
            "ranking_reason": "Strong first option",
        }
    )
    technical = TechnicalReport(
        verdict="pass",
        checks=(),
        video_presentation=MsInterval(start_ms=0, end_ms=130_000),
        audio_presentation=MsInterval(start_ms=0, end_ms=130_000),
    )
    profile = ModelProfile(provider="video", model="gemini-3.8-flash", options={})
    context = CallContext(
        job_id="job",
        logical_call_id="review-1",
        deadline_at=datetime.now(UTC) + timedelta(minutes=5),
        role="clip_review",
        recorder=Recorder(),
    )
    return clip, candidate, technical, profile, context


def response(**changes):
    data = {
        "schema_version": "2",
        "scores": {name: 2 for name in DIMENSIONS},
        "evidence": [
            {
                "dimension": name,
                "explanation": f"Visible {name}",
                "output_intervals": [{"start_ms": 10_000, "end_ms": 11_000}],
                "uncertain": False,
            }
            for name in DIMENSIONS
        ],
        "checks": {
            "dialogue_complete": "pass",
            "context_complete": "pass",
            "cross_episode_continuity": "pass",
            "story_progression": "pass",
            "highlight_present": "pass",
            "ending_unresolved": "pass",
        },
        "findings": [],
    }
    data.update(changes)
    return data


def test_review_receives_only_actual_clip_and_output_rules():
    from auto_clip.editing.review import review_bundle_clip

    clip, _, technical, profile, context = fixture()
    backend = Backend(response())
    report = asyncio.run(
        review_bundle_clip(clip, technical, BundleClipPolicy(), backend, profile, context)
    )
    assert report.verdict == "pass"
    request = backend.requests[0]
    assert request.role == "clip_review" and request.media == (clip.media,)
    assert request.payload == {
        "schema_version": "2",
        "duration_ms": 130_000,
        "minimum_scores": BundleClipPolicy().minimum_scores.model_dump(),
        "edit_joins_ms": [65_000],
        "joins_between_inputs_ms": [65_000],
    }
    assert "episode" not in str(request.payload).lower()
    assert "source" not in str(request.payload).lower()
    assert "story_graph" not in str(request.payload)
    interval_schema = request.output_schema["$defs"]["MsInterval"]["properties"]
    assert interval_schema["start_ms"]["maximum"] == 129_999
    assert interval_schema["end_ms"]["maximum"] == 130_000


@pytest.mark.parametrize(
    "response_change",
    [
        {"scores": {name: (1 if name == "comprehensibility" else 2) for name in DIMENSIONS}},
        {"checks": response()["checks"] | {"cross_episode_continuity": "fail"}},
        {"checks": response()["checks"] | {"dialogue_complete": "fail"}},
        {"checks": response()["checks"] | {"ending_unresolved": "fail"}},
        {"checks": response()["checks"] | {"context_complete": "uncertain"}},
        {"evidence": response()["evidence"][:-1]},
        {
            "evidence": response()["evidence"][:-1]
            + [
                {
                    "dimension": "continuity",
                    "explanation": "maybe",
                    "output_intervals": [{"start_ms": 1, "end_ms": 2}],
                    "uncertain": True,
                }
            ]
        },
        {
            "findings": [
                {
                    "category": "discontinuity",
                    "message": "Cross-episode leap",
                    "interval": {"start_ms": 64_900, "end_ms": 65_100},
                    "uncertain": False,
                }
            ]
        },
    ],
)
def test_high_scores_cannot_override_hard_or_uncertain_defect(response_change):
    from auto_clip.editing.review import review_bundle_clip

    clip, _, technical, profile, context = fixture()
    report = asyncio.run(
        review_bundle_clip(
            clip,
            technical,
            BundleClipPolicy(),
            Backend(response(**response_change)),
            profile,
            context,
        )
    )
    assert report.verdict != "pass"
    assert report.defects


def test_review_rejects_invalid_output_time_and_malformed_model_output():
    from auto_clip.editing.review import review_bundle_clip

    clip, _, technical, profile, context = fixture()
    bad = response()
    bad["evidence"][0]["output_intervals"] = [{"start_ms": 130_000, "end_ms": 131_000}]
    with pytest.raises(ProviderError, match="malformed") as error:
        asyncio.run(
            review_bundle_clip(clip, technical, BundleClipPolicy(), Backend(bad), profile, context)
        )
    assert error.value.code == "invalid_model_output"
    with pytest.raises(ProviderError):
        asyncio.run(
            review_bundle_clip(
                clip, technical, BundleClipPolicy(), Backend({"garbage": True}), profile, context
            )
        )


def test_technical_failure_cannot_be_semantically_passed_or_spend_review_call():
    from auto_clip.editing.review import review_bundle_clip

    clip, _, technical, profile, context = fixture()
    backend = Backend(response())
    with pytest.raises(ValueError, match="technical"):
        asyncio.run(
            review_bundle_clip(
                clip,
                technical.model_copy(update={"verdict": "fail"}),
                BundleClipPolicy(),
                backend,
                profile,
                context,
            )
        )
    assert backend.requests == []


def test_recovery_repairs_local_cut_once_and_never_changes_episode():
    from auto_clip.editing.recovery import choose_bundle_recovery
    from auto_clip.models import BundleQualityReport, BundleRecoveryOptions

    clip, candidate, _, _, _ = fixture()
    report = BundleQualityReport.model_validate(
        {
            "candidate_id": "first",
            "bundle_hash": BUNDLE,
            "verdict": "fail",
            "scores": response()["scores"],
            "evidence": response()["evidence"],
            "checks": response()["checks"],
            "defects": [
                {
                    "code": "candidate_invalid",
                    "stage": "clip_review",
                    "message": "Dialogue cut",
                    "time_axis": "output",
                    "interval": {"start_ms": 64_900, "end_ms": 65_000},
                    "category": "boundary",
                }
            ],
        }
    )
    options = BundleRecoveryOptions(
        clip=clip,
        current_candidate=candidate,
        alternatives=(),
        allowed_source_ranges=(
            BundleSourceSegment(
                episode_id="ep-1",
                source_hash=HASH,
                start_ms=0,
                end_ms=80_000,
                evidence_ids=("event-1",),
            ),
        ),
    )
    budget = RecoveryBudget(
        remaining_planning_calls=1,
        remaining_review_calls=1,
        remaining_renders=1,
        remaining_recovery_rounds=1,
    )
    action = choose_bundle_recovery(report, options, budget)
    assert action.action == "repair" and action.repair is not None
    assert action.repair.editable_segment_indices == (0,)
    assert action.repair.version == 2
    assert {part.episode_id for part in action.repair.allowed_source_ranges} == {"ep-1"}
    assert action.candidate_id is None
    assert (
        choose_bundle_recovery(
            report,
            options.model_copy(update={"clip": clip.model_copy(update={"render_attempt": 2})}),
            budget,
        ).action
        == "stop"
    )


def test_recovery_switches_for_narrative_direction_or_no_repair_budget():
    from auto_clip.editing.recovery import choose_bundle_recovery
    from auto_clip.models import BundleQualityReport, BundleRecoveryOptions

    clip, candidate, _, _, _ = fixture()
    alternative = candidate.model_copy(update={"candidate_id": "second", "rank": 2})
    report = BundleQualityReport.model_validate(
        {
            "candidate_id": "first",
            "bundle_hash": BUNDLE,
            "verdict": "fail",
            "scores": response()["scores"],
            "evidence": response()["evidence"],
            "checks": response()["checks"],
            "defects": [
                {
                    "code": "candidate_invalid",
                    "stage": "clip_review",
                    "message": "No narrative direction",
                    "category": "narrative_direction",
                }
            ],
        }
    )
    options = BundleRecoveryOptions(
        clip=clip, current_candidate=candidate, alternatives=(alternative,)
    )
    budget = RecoveryBudget(
        remaining_planning_calls=0,
        remaining_review_calls=1,
        remaining_renders=1,
        remaining_recovery_rounds=1,
    )
    action = choose_bundle_recovery(report, options, budget)
    assert (
        action.action == "next_candidate"
        and action.candidate_id == "second"
        and action.repair is None
    )
    no_budget = budget.model_copy(update={"remaining_recovery_rounds": 0})
    stopped = choose_bundle_recovery(report, options, no_budget)
    assert stopped.action == "stop" and stopped.terminal_status == "no_suitable_clip"
    assert (
        choose_bundle_recovery(
            report, options.model_copy(update={"alternatives": ()}), budget
        ).terminal_status
        == "no_suitable_clip"
    )


def test_recovery_rejects_mismatched_bundle_and_requires_remaining_resources():
    from auto_clip.editing.recovery import choose_bundle_recovery
    from auto_clip.models import BundleQualityReport, BundleRecoveryOptions

    clip, candidate, _, _, _ = fixture()
    report = BundleQualityReport.model_validate(
        {
            "candidate_id": "first",
            "bundle_hash": BUNDLE,
            "verdict": "fail",
            "scores": response()["scores"],
            "evidence": response()["evidence"],
            "checks": response()["checks"],
            "defects": [
                {
                    "code": "narrative_uncertain",
                    "stage": "clip_review",
                    "message": "Unclear",
                    "category": "uncertainty",
                }
            ],
        }
    )
    options = BundleRecoveryOptions(
        clip=clip,
        current_candidate=candidate,
        alternatives=(candidate.model_copy(update={"candidate_id": "second"}),),
    )
    budget = RecoveryBudget(
        remaining_planning_calls=1,
        remaining_review_calls=0,
        remaining_renders=1,
        remaining_recovery_rounds=1,
    )
    assert choose_bundle_recovery(report, options, budget).action == "stop"
    with pytest.raises(ValueError, match="bundle"):
        choose_bundle_recovery(report.model_copy(update={"bundle_hash": "e" * 64}), options, budget)


def test_longform_policy_cannot_weaken_content_admission_scores():
    from pydantic import ValidationError

    minimum = BundleClipPolicy().minimum_scores.model_dump()
    for dimension in DIMENSIONS:
        weaker = minimum | {dimension: minimum[dimension] - 1}
        with pytest.raises(ValidationError, match="minimum_scores"):
            BundleClipPolicy(minimum_scores=QualityScores(**weaker))


def test_provider_failure_propagates_as_processing_error_without_content_report():
    from auto_clip.editing.review import review_bundle_clip

    clip, _, technical, profile, context = fixture()
    backend = Backend(
        error=ProviderError("Unavailable", stage="clip_review", code="provider_unavailable")
    )
    with pytest.raises(ProviderError) as error:
        asyncio.run(
            review_bundle_clip(clip, technical, BundleClipPolicy(), backend, profile, context)
        )
    assert error.value.code == "provider_unavailable"
    assert len(backend.requests) == 1


def test_trim_only_boundary_repair_can_use_existing_source_range():
    from auto_clip.editing.recovery import choose_bundle_recovery
    from auto_clip.models import BundleQualityReport, BundleRecoveryOptions

    clip, candidate, _, _, _ = fixture()
    report = BundleQualityReport.model_validate(
        {
            "candidate_id": "first",
            "bundle_hash": BUNDLE,
            "verdict": "fail",
            "scores": response()["scores"],
            "evidence": response()["evidence"],
            "checks": response()["checks"],
            "defects": [
                {
                    "code": "candidate_invalid",
                    "stage": "clip_review",
                    "message": "Opening starts midway through an action",
                    "category": "boundary",
                    "time_axis": "output",
                    "interval": {"start_ms": 0, "end_ms": 1000},
                }
            ],
        }
    )
    options = BundleRecoveryOptions(
        clip=clip,
        current_candidate=candidate,
        allowed_source_ranges=candidate.segments,
    )
    budget = RecoveryBudget(
        remaining_planning_calls=1,
        remaining_review_calls=1,
        remaining_renders=1,
        remaining_recovery_rounds=1,
    )
    action = choose_bundle_recovery(report, options, budget)
    assert action.action == "repair" and action.repair.editable_segment_indices == (0,)


def test_local_missing_context_remains_repairable_despite_low_understanding_score():
    from auto_clip.editing.recovery import choose_bundle_recovery
    from auto_clip.editing.review import review_bundle_clip
    from auto_clip.models import BundleRecoveryOptions

    clip, candidate, technical, profile, context = fixture()
    scores = response()["scores"] | {"comprehensibility": 1}
    findings = [
        {
            "category": "missing_context",
            "message": "A key explanation is skipped at the transition",
            "interval": {"start_ms": 64_000, "end_ms": 65_000},
            "uncertain": False,
        }
    ]
    report = asyncio.run(
        review_bundle_clip(
            clip,
            technical,
            BundleClipPolicy(),
            Backend(response(scores=scores, findings=findings)),
            profile,
            context,
        )
    )
    assert report.verdict == "fail"
    options = BundleRecoveryOptions(
        clip=clip,
        current_candidate=candidate,
        allowed_source_ranges=(
            BundleSourceSegment(
                episode_id="ep-1",
                source_hash=HASH,
                start_ms=0,
                end_ms=80_000,
                evidence_ids=("event-1",),
            ),
        ),
    )
    budget = RecoveryBudget(
        remaining_planning_calls=1,
        remaining_review_calls=1,
        remaining_renders=1,
        remaining_recovery_rounds=1,
    )
    assert choose_bundle_recovery(report, options, budget).action == "repair"


def test_empty_finding_message_is_normalized_as_invalid_model_output():
    from auto_clip.editing.review import review_bundle_clip

    clip, _, technical, profile, context = fixture()
    bad = response(
        findings=[
            {
                "category": "boundary",
                "message": "",
                "interval": None,
                "uncertain": False,
            }
        ]
    )
    with pytest.raises(ProviderError) as error:
        asyncio.run(
            review_bundle_clip(clip, technical, BundleClipPolicy(), Backend(bad), profile, context)
        )
    assert error.value.code == "invalid_model_output"
