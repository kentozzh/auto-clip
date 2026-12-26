"""Domain boundaries that must survive validation and persisted JSON round trips."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from auto_clip.config import AppConfig, freeze_config
from auto_clip.models import (
    CandidateBatch,
    ClipCandidate,
    ClipPolicy,
    InputAsset,
    JobManifest,
    JobResult,
    MediaRef,
    MsInterval,
    PtsInterval,
    QualityAssessment,
    QualityReport,
    QualityScores,
    Rational,
    RecoveryAction,
    RenderedClip,
    RenderMap,
    RenderSegment,
    RepairInstruction,
    SourceSegment,
    Transcript,
    ValidatedPlan,
    Word,
)

SOURCE_HASH = "a" * 64


@pytest.mark.parametrize(
    "dimension",
    [
        "opening_hook",
        "comprehensibility",
        "conflict_progression",
        "highlight",
        "ending_suspense",
        "continuity",
    ],
)
def test_policy_cannot_weaken_accepted_quality_gate(dimension):
    scores = ClipPolicy().minimum_scores.model_dump()
    scores[dimension] -= 1
    with pytest.raises(ValidationError, match="minimum_scores"):
        ClipPolicy(minimum_scores=QualityScores(**scores))


def test_policy_can_tighten_quality_gate_without_changing_score_scale():
    policy = ClipPolicy()
    strict_scores = {name: 2 for name in policy.minimum_scores.model_dump()}
    stricter = ClipPolicy(minimum_scores=QualityScores(**strict_scores))
    assert ClipPolicy.model_validate_json(stricter.model_dump_json()) == stricter
    # A failed actual assessment must still be representable independently of policy.
    assert QualityScores(**{name: 0 for name in strict_scores}).opening_hook == 0


@pytest.mark.parametrize("start,end", [(0, 0), (10, 9), (-1, 10), (0.5, 10), (False, 10)])
def test_intervals_reject_empty_reversed_negative_and_noninteger_times(start, end):
    with pytest.raises(ValidationError):
        MsInterval(start_ms=start, end_ms=end)


def test_half_open_intervals_allow_adjacent_rendered_segments():
    mapping = RenderMap(
        segments=(
            RenderSegment(
                source_start_ms=100, source_end_ms=200, output_start_ms=0, output_end_ms=100
            ),
            RenderSegment(
                source_start_ms=200, source_end_ms=350, output_start_ms=100, output_end_ms=250
            ),
        )
    )
    assert mapping.model_dump(mode="json")["segments"][-1]["output_end_ms"] == 250


def test_repair_instruction_binds_base_candidate_and_editable_segments():
    segment = SourceSegment(
        start_ms=0, end_ms=5_000, source_hash=SOURCE_HASH, evidence_ids=("event-1",)
    )
    assessment = QualityAssessment(
        scores=QualityScores(**{name: 2 for name in QualityScores.model_fields})
    )
    base = ClipCandidate(
        candidate_id="candidate-1",
        source_hash=SOURCE_HASH,
        segments=(segment,),
        quality=assessment,
        rank=1,
        ranking_reason="opening",
    )
    defect = {"code": "candidate_invalid", "stage": "quality", "message": "opening too late"}
    payload = {
        "candidate_id": "candidate-1",
        "defects": [defect],
        "allowed_source_ranges": [segment],
        "version": 2,
        "base_candidate": base,
        "editable_segment_indices": [0],
    }
    repair = RepairInstruction.model_validate(payload)
    assert repair.base_candidate == base
    for change in (
        {"candidate_id": "different"},
        {"version": 3},
        {"editable_segment_indices": [1]},
        {"editable_segment_indices": [0, 0]},
        {"allowed_source_ranges": [segment.model_copy(update={"source_hash": "b" * 64})]},
    ):
        with pytest.raises(ValidationError):
            RepairInstruction.model_validate(payload | change)


def test_rational_pts_round_trip_retains_precision_and_negative_origin():
    interval = PtsInterval(
        start_pts=Rational(numerator=-9007199254740993, denominator=90000),
        end_pts=Rational(numerator=-9007199254740992, denominator=90000),
    )
    serialized = interval.model_dump_json()
    assert json.loads(serialized)["start_pts"] == {
        "numerator": -9007199254740993,
        "denominator": 90000,
    }
    assert PtsInterval.model_validate_json(serialized) == interval
    with pytest.raises(ValidationError):
        PtsInterval(start_pts=interval.end_pts, end_pts=interval.start_pts)


@pytest.mark.parametrize("denominator", [0, -1, 0.5, True])
def test_rational_rejects_undefined_or_inexact_denominators(denominator):
    with pytest.raises(ValidationError):
        Rational(numerator=1, denominator=denominator)


@pytest.mark.parametrize(
    "segments",
    [
        [(100, 200, 0, 99)],  # Silent speed change.
        [(100, 200, 1, 101)],  # Leading output gap.
        [(100, 200, 0, 100), (300, 400, 101, 201)],  # Gap.
        [(100, 200, 0, 100), (300, 400, 99, 199)],  # Overlap.
        [(300, 400, 0, 100), (100, 200, 100, 200)],  # Reordered source.
        [(100, 200, 0, 100), (199, 299, 100, 200)],  # Repeated source.
        [(100, 100, 0, 100)],  # Empty source.
        [(100, 200, 100, 0)],  # Reversed output.
    ],
)
def test_render_map_rejects_misleading_mappings(segments):
    with pytest.raises(ValidationError):
        RenderMap(
            segments=tuple(
                {
                    "source_start_ms": start,
                    "source_end_ms": end,
                    "output_start_ms": output_start,
                    "output_end_ms": output_end,
                }
                for start, end, output_start, output_end in segments
            )
        )


def test_validated_plan_requires_mapping_to_describe_the_retained_source():
    retained = SourceSegment(
        start_ms=100, end_ms=200, source_hash=SOURCE_HASH, evidence_ids=("event-1",)
    )
    mapping = RenderMap(
        segments=(
            RenderSegment(
                source_start_ms=101,
                source_end_ms=201,
                output_start_ms=0,
                output_end_ms=100,
            ),
        )
    )
    with pytest.raises(ValidationError, match="retained"):
        ValidatedPlan(
            candidate_id="candidate-1",
            source_hash=SOURCE_HASH,
            segments=(retained,),
            render_map=mapping,
        )


def test_validated_plan_rejects_cross_episode_source():
    retained = SourceSegment(
        start_ms=100, end_ms=200, source_hash="b" * 64, evidence_ids=("event-1",)
    )
    mapping = RenderMap(
        segments=(
            RenderSegment(
                source_start_ms=100,
                source_end_ms=200,
                output_start_ms=0,
                output_end_ms=100,
            ),
        )
    )
    with pytest.raises(ValidationError, match="source_hash"):
        ValidatedPlan(
            candidate_id="candidate-1",
            source_hash=SOURCE_HASH,
            segments=(retained,),
            render_map=mapping,
        )


def test_input_asset_does_not_require_media_probe_and_rejects_extra_fields():
    payload = {
        "asset_id": "asset-1",
        "sha256": SOURCE_HASH,
        "path": Path("jobs/1/source.mp4"),
        "original_name": "episode.mp4",
        "size_bytes": 100,
    }
    asset = InputAsset(**payload)
    assert InputAsset.model_validate_json(asset.model_dump_json()) == asset
    with pytest.raises(ValidationError, match="extra_forbidden"):
        InputAsset(**payload, api_key="do-not-store-credentials")


def test_transcript_preserves_raw_display_text_and_cannot_be_mutated():
    words = [
        Word(
            word_id="word-1",
            start_ms=0,
            end_ms=100,
            raw_text="twenty",
            display_text="20",
            confidence=0.9,
        )
    ]
    transcript = Transcript(words=words, trustworthy=True)
    words.clear()
    restored = Transcript.model_validate_json(transcript.model_dump_json())
    assert [(word.raw_text, word.display_text) for word in restored.words] == [("twenty", "20")]
    with pytest.raises(ValidationError, match="frozen_instance"):
        restored.words[0].end_ms = 10
    assert isinstance(restored.words, tuple)


def test_empty_transcript_requires_explicit_content_reason():
    with pytest.raises(ValidationError, match="empty_reason"):
        Transcript()
    assert Transcript(empty_reason="no_audio", trustworthy=False).words == ()


def test_word_interval_cannot_silently_coerce_fractional_milliseconds():
    with pytest.raises(ValidationError):
        Word(word_id="w", start_ms=1.5, end_ms=2, raw_text="a", display_text="a", confidence=0.8)


def test_quality_report_retains_uncertainty_and_locatable_defect():
    report = QualityReport(
        verdict="uncertain",
        quality=QualityAssessment(
            scores=QualityScores(
                opening_hook=1,
                comprehensibility=2,
                conflict_progression=1,
                highlight=1,
                ending_suspense=1,
                continuity=1,
            )
        ),
        defects=(
            {
                "code": "narrative_uncertain",
                "stage": "clip_review",
                "message": "The referent is unclear.",
                "interval": {"start_ms": 100, "end_ms": 300},
            },
        ),
        dialogue_complete="uncertain",
    )
    restored = QualityReport.model_validate_json(report.model_dump_json())
    assert restored.verdict == "uncertain"
    assert restored.defects[0].interval == MsInterval(start_ms=100, end_ms=300)
    with pytest.raises(ValidationError):
        QualityScores.model_validate({**report.quality.scores.model_dump(), "highlight": 3})


def test_recovery_action_cannot_select_two_branches():
    with pytest.raises(ValidationError):
        RecoveryAction(action="stop", candidate_id="candidate-2", reason="done")
    with pytest.raises(ValidationError):
        RecoveryAction(action="repair", reason="boundary defect")
    action = RecoveryAction(action="next_candidate", candidate_id="candidate-2", reason="try next")
    assert RecoveryAction.model_validate_json(action.model_dump_json()) == action


def test_rendered_clip_can_preserve_a_separate_srt_artifact():
    clip = RenderedClip(
        candidate_id="candidate-1",
        source_hash=SOURCE_HASH,
        media=MediaRef(
            path="staging/clip.mp4", sha256="b" * 64, mime_type="video/mp4", kind="video"
        ),
        render_map=RenderMap(
            segments=(
                RenderSegment(
                    source_start_ms=500,
                    source_end_ms=1000,
                    output_start_ms=0,
                    output_end_ms=500,
                ),
            )
        ),
        duration_ms=500,
        render_attempt=1,
        subtitle=MediaRef(
            path="staging/clip.srt",
            sha256="c" * 64,
            mime_type="application/x-subrip",
            kind="subtitle",
        ),
    )
    restored = RenderedClip.model_validate_json(clip.model_dump_json())
    assert restored.subtitle.path == Path("staging/clip.srt")
    assert restored.subtitle.kind == "subtitle"


def test_job_manifest_round_trip_includes_typed_secret_free_snapshot(config_data):
    manifest = JobManifest(
        job_id="job-1",
        status="no_suitable_clip",
        source_hash=SOURCE_HASH,
        config_snapshot=freeze_config(AppConfig.model_validate(config_data)),
        reasons=(
            {
                "code": "no_candidate_passed",
                "stage": "clip_review",
                "message": "Both candidates lacked required context.",
            },
        ),
    )
    result = JobResult(job_id="job-1", status="no_suitable_clip", manifest=manifest)
    restored = JobResult.model_validate_json(result.model_dump_json())
    assert restored.manifest.config_snapshot.config.roles["asr"] == "asr_default"
    assert restored.manifest.reasons[0].code == "no_candidate_passed"
    assert restored.manifest.files == ()
    assert "$defs" in JobManifest.model_json_schema()


def test_job_result_cannot_claim_a_different_manifest_state(config_data):
    manifest = JobManifest(
        job_id="job-1",
        status="no_suitable_clip",
        source_hash=SOURCE_HASH,
        config_snapshot=freeze_config(AppConfig.model_validate(config_data)),
    )
    with pytest.raises(ValidationError, match="manifest"):
        JobResult(job_id="job-1", status="succeeded", manifest=manifest)


def test_candidate_batch_preserves_structured_planning_rejections():
    batch = CandidateBatch(
        candidates=(),
        rejected=(
            {
                "candidate_id": "candidate-2",
                "reasons": (
                    {
                        "code": "candidate_invalid",
                        "stage": "edit_planning",
                        "message": "Missing prerequisite event e1",
                    },
                ),
            },
        ),
        empty_reason="No grounded candidate",
    )
    restored = CandidateBatch.model_validate_json(batch.model_dump_json())
    assert restored.rejected[0].reasons[0].code == "candidate_invalid"
