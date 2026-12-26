"""A v2 EDL must preserve local source identity and safe story boundaries."""

from auto_clip.models import BundleCandidateBatch, BundleClipPolicy, BundleEvidence
from tests.unit.test_bundle_planning import candidate, inputs, run


def _per_frame_evidence():
    evidence, graph = inputs()
    data = evidence.model_dump(mode="json")
    for item in data["items"]:
        offset = 0 if item["episode"]["episode_index"] == 2 else 5_000
        timeline = item["evidence"]["timeline"]
        timeline["common_origin"] = {"numerator": offset, "denominator": 1000}
        timeline["streams"][0]["points"] = [
            {
                "original_pts": {"numerator": ms + offset, "denominator": 1},
                "normalized_pts": {"numerator": ms, "denominator": 1},
            }
            for ms in range(0, 90_000, 1000)
        ]
        shot = item["evidence"]["boundaries"]["shots"][0]
        shot["pts"]["start_pts"] = {"numerator": offset, "denominator": 1}
        shot["pts"]["end_pts"] = {"numerator": offset + 90_000, "denominator": 1}
    return BundleEvidence.model_validate(data), graph


def _planned(evidence, graph):
    batch, _ = run(
        {"schema_version": "2", "candidates": [candidate(evidence)], "empty_reason": None},
        evidence,
        graph,
    )
    assert len(batch.candidates) == 1
    return batch


def test_validated_map_keeps_each_episode_pts_and_continuous_output():
    from auto_clip.editing.validation import validate_bundle_candidates

    evidence, graph = _per_frame_evidence()
    result = validate_bundle_candidates(
        _planned(evidence, graph), evidence, graph, BundleClipPolicy()
    )
    assert not result.rejected
    mapped = result.valid[0].render_map.segments
    assert [
        (s.episode_id, s.source_start_ms, s.source_end_ms, s.output_start_ms, s.output_end_ms)
        for s in mapped
    ] == [
        ("ep-2", 0, 60_000, 0, 60_000),
        ("ep-3", 0, 90_000, 60_000, 150_000),
    ]
    assert mapped[0].source_start_pts.numerator == 0
    assert mapped[1].source_start_pts.numerator == 5_000
    assert mapped[1].source_end_pts.numerator == 95_000


def test_validation_rejects_changed_source_even_after_planning():
    from auto_clip.editing.validation import validate_bundle_candidates

    evidence, graph = _per_frame_evidence()
    original = _planned(evidence, graph).candidates[0]
    altered = original.model_copy(
        update={
            "segments": (
                original.segments[0],
                original.segments[1].model_copy(update={"source_hash": "c" * 64}),
            )
        }
    )
    result = validate_bundle_candidates(
        BundleCandidateBatch(candidates=(altered,)), evidence, graph, BundleClipPolicy()
    )
    assert not result.valid
    assert result.rejected[0].candidate_id == "c1"
    assert any("source" in issue.message.lower() for issue in result.rejected[0].reasons)


def test_validation_extends_cut_inside_a_retained_event_to_its_boundary():
    from auto_clip.editing.validation import validate_bundle_candidates

    evidence, graph = _per_frame_evidence()
    original = _planned(evidence, graph).candidates[0]
    changed = original.model_copy(
        update={
            "segments": (
                original.segments[0].model_copy(update={"end_ms": 59_000}),
                original.segments[1],
            )
        }
    )
    result = validate_bundle_candidates(
        BundleCandidateBatch(candidates=(changed,)), evidence, graph, BundleClipPolicy()
    )
    assert not result.rejected
    assert result.valid[0].segments[0].end_ms == 60_000


def test_validation_preserves_a_speaker_utterance_at_the_cut():
    from auto_clip.editing.validation import validate_bundle_candidates

    evidence, graph = _per_frame_evidence()
    data = evidence.model_dump(mode="json")
    data["items"][0]["evidence"]["transcript"] = {
        "trustworthy": True,
        "words": [
            {
                "word_id": "w1",
                "raw_text": "wait",
                "display_text": "Wait",
                "confidence": 0.95,
                "start_ms": 58_000,
                "end_ms": 61_000,
                "utterance_id": "u1",
            }
        ],
        "utterances": [
            {
                "utterance_id": "u1",
                "text": "Wait",
                "word_ids": ["w1"],
                "start_ms": 58_000,
                "end_ms": 62_000,
            }
        ],
    }
    later_event = data["items"][0]["evidence"]["events"]["events"][2]
    later_event["start_ms"] = 70_000
    later_event["evidence"][0]["start_ms"] = 70_000
    evidence = BundleEvidence.model_validate(data)
    original = _planned(evidence, graph).candidates[0]
    changed = original.model_copy(
        update={
            "segments": (
                original.segments[0].model_copy(update={"end_ms": 59_000}),
                original.segments[1],
            )
        }
    )
    result = validate_bundle_candidates(
        BundleCandidateBatch(candidates=(changed,)), evidence, graph, BundleClipPolicy()
    )
    assert not result.rejected
    assert result.valid[0].segments[0].end_ms == 62_000


def test_repaired_candidate_version_two_remains_renderable():
    from auto_clip.editing.validation import validate_bundle_candidates

    evidence, graph = _per_frame_evidence()
    original = _planned(evidence, graph).candidates[0]
    repaired = original.model_copy(update={"version": 2})
    result = validate_bundle_candidates(
        BundleCandidateBatch(candidates=(repaired,)), evidence, graph, BundleClipPolicy()
    )
    assert len(result.valid) == 1
    assert result.valid[0].version == 2


def test_fractional_frame_pts_snap_once_without_cascading_to_earlier_frames():
    from auto_clip.editing.validation import _align_segment
    from auto_clip.models import BundleSourceSegment, EpisodeEvidence

    evidence, _ = _per_frame_evidence()
    item = evidence.items[0]
    data = item.evidence.model_dump(mode="json")
    stream = data["timeline"]["streams"][0]
    stream["original_time_base"] = {"numerator": 1, "denominator": 30000}
    stream["normalized_time_base"] = {"numerator": 1, "denominator": 30000}
    stream["points"] = [
        {
            "original_pts": {"numerator": n * 1001, "denominator": 1},
            "normalized_pts": {"numerator": n * 1001, "denominator": 1},
        }
        for n in range(2698)
    ]
    data["boundaries"]["shots"][0]["pts"]["end_pts"] = {
        "numerator": 2_700_000,
        "denominator": 1,
    }
    data["events"]["events"] = []
    source = EpisodeEvidence.model_validate(data)
    segment = BundleSourceSegment(
        episode_id="ep-2",
        source_hash=item.episode.asset.sha256,
        start_ms=61_500,
        end_ms=65_500,
        evidence_ids=("shot-1",),
    )
    aligned, _, _, _ = _align_segment(segment, source)
    assert 61_490 <= aligned.start_ms <= 61_500
    assert 65_500 <= aligned.end_ms <= 65_540
