"""Only trustworthy, fully retained ASR utterances become mapped sidecar cues."""

from datetime import UTC, datetime, timedelta

from auto_clip.editing.validation import validate_bundle_candidates
from auto_clip.models import BundleClipPolicy, BundleEvidence
from tests.unit.test_bundle_cut_constraints import _per_frame_evidence, _planned


def test_subtitle_sidecar_maps_each_episode_to_output_time(tmp_path):
    from auto_clip.media.subtitles import write_bundle_subtitles

    evidence, graph = _per_frame_evidence()
    data = evidence.model_dump(mode="json")
    for item, text in zip(data["items"], ("Where is he?", "At the door."), strict=True):
        item["evidence"]["transcript"] = {
            "trustworthy": True,
            "words": [
                {
                    "word_id": "w1",
                    "raw_text": text,
                    "display_text": text,
                    "confidence": 0.95,
                    "start_ms": 1000 if text.startswith("Where") else 2000,
                    "end_ms": 3000 if text.startswith("Where") else 4000,
                    "utterance_id": "u1",
                }
            ],
            "utterances": [
                {
                    "utterance_id": "u1",
                    "text": text,
                    "word_ids": ["w1"],
                    "start_ms": 1000 if text.startswith("Where") else 2000,
                    "end_ms": 3000 if text.startswith("Where") else 4000,
                }
            ],
        }
    evidence = BundleEvidence.model_validate(data)
    plan = validate_bundle_candidates(
        _planned(evidence, graph), evidence, graph, BundleClipPolicy()
    ).valid[0]
    sidecar = write_bundle_subtitles(
        plan, evidence, tmp_path, datetime.now(UTC) + timedelta(seconds=30)
    )
    assert sidecar is not None
    content = sidecar.path.read_text(encoding="utf-8-sig")
    assert "00:00:01,000 --> 00:00:03,000\nWhere is he?" in content
    assert "00:01:02,000 --> 00:01:04,000\nAt the door." in content


def test_untrustworthy_transcript_does_not_create_sidecar(tmp_path):
    from auto_clip.media.subtitles import write_bundle_subtitles

    evidence, graph = _per_frame_evidence()
    plan = validate_bundle_candidates(
        _planned(evidence, graph), evidence, graph, BundleClipPolicy()
    ).valid[0]
    assert (
        write_bundle_subtitles(plan, evidence, tmp_path, datetime.now(UTC) + timedelta(seconds=30))
        is None
    )


def test_model_candidate_id_cannot_move_subtitle_outside_output_directory(tmp_path):
    from auto_clip.media.subtitles import write_bundle_subtitles

    evidence, graph = _per_frame_evidence()
    data = evidence.model_dump(mode="json")
    data["items"][0]["evidence"]["transcript"] = {
        "trustworthy": True,
        "words": [
            {
                "word_id": "w1",
                "raw_text": "Wait",
                "display_text": "Wait",
                "confidence": 0.9,
                "start_ms": 1000,
                "end_ms": 2000,
                "utterance_id": "u1",
            }
        ],
        "utterances": [
            {
                "utterance_id": "u1",
                "text": "Wait",
                "word_ids": ["w1"],
                "start_ms": 1000,
                "end_ms": 2000,
            }
        ],
    }
    evidence = BundleEvidence.model_validate(data)
    plan = validate_bundle_candidates(
        _planned(evidence, graph), evidence, graph, BundleClipPolicy()
    ).valid[0]
    evil = plan.model_copy(update={"candidate_id": "../victim"})
    output_dir = tmp_path / "output"
    sidecar = write_bundle_subtitles(
        evil, evidence, output_dir, datetime.now(UTC) + timedelta(seconds=30)
    )
    assert sidecar is not None
    assert sidecar.path.resolve().parent == output_dir.resolve()
