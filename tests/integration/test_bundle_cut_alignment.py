"""Align a real VFR second episode without mixing its PTS with episode one."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from fractions import Fraction

import pytest

from auto_clip.media.boundaries import detect_boundaries
from auto_clip.media.prepare import prepare_media
from auto_clip.models import (
    BundleCandidateBatch,
    BundleClipCandidate,
    BundleClipPolicy,
    BundleEvidence,
    BundleSourceSegment,
    EpisodeEvidence,
    StoryGraph,
)
from tests.fixtures.build_media import build_media
from tests.unit.test_bundle_planning import candidate, inputs


def test_rounded_episode_edges_map_to_exact_pts_without_truncating_protected_event():
    from auto_clip.editing.validation import _align_segment

    bundle, _ = inputs()
    raw = bundle.items[0].evidence.model_dump()
    stream = raw["timeline"]["streams"][0]
    base = {"numerator": 1, "denominator": 90000}
    first = {"numerator": 10322, "denominator": 1}  # 114.689 ms
    last = {"numerator": 90040, "denominator": 1}  # 1000.444 ms
    stream.update(original_time_base=base, normalized_time_base=base,
                  points=[{"original_pts": first, "normalized_pts": first}])
    shot = raw["boundaries"]["shots"][0]
    shot.update(start_ms=114, end_ms=1001, pts={"start_pts": first, "end_pts": last})
    event = raw["events"]["events"][0]
    event.update(start_ms=114, end_ms=1001)
    event["evidence"][0].update(start_ms=114, end_ms=1001)
    raw["events"]["events"] = (event,)
    raw["source_duration_ms"] = 1001
    evidence = EpisodeEvidence.model_validate(raw)
    request = BundleSourceSegment(
        episode_id="ep-2", source_hash="a" * 64, start_ms=114, end_ms=1001,
        evidence_ids=("event-1",),
    )
    aligned, start_pts, end_pts, time_base = _align_segment(request, evidence)
    assert aligned == request
    assert (start_pts, end_pts, time_base) == (10322, 90040, Fraction(1, 90000))
    for outside in ({"start_ms": 113}, {"end_ms": 1002}):
        with pytest.raises(ValueError, match="outside observed video"):
            _align_segment(request.model_copy(update=outside), evidence)


@pytest.mark.parametrize(("speech", "expected_start"), [(False, 9990), (True, 0)])
def test_estimated_event_edge_tolerance_never_relaxes_measured_speech_protection(
    speech, expected_start
):
    from auto_clip.editing.validation import _align_segment

    bundle, _ = inputs()
    raw = bundle.items[0].evidence.model_dump()
    raw["timeline"]["streams"][0]["points"] = tuple(
        {"original_pts": {"numerator": n, "denominator": 1},
         "normalized_pts": {"numerator": n, "denominator": 1}}
        for n in (0, 9990, 10200, 20000)
    )
    raw["boundaries"]["shots"][0]["pts"]["end_pts"]["numerator"] = 90000
    raw["events"]["events"][0]["end_ms"] = 10000
    raw["events"]["events"][0]["evidence"][0]["end_ms"] = 10000
    if speech:
        raw["boundaries"]["speech_regions"] = (
            {"region_id": "speech", "start_ms": 9900, "end_ms": 10010},
        )
    request = BundleSourceSegment(
        episode_id="ep-2", source_hash="a" * 64, start_ms=10000, end_ms=90000,
        evidence_ids=("event-2",),
    )
    aligned, _, _, _ = _align_segment(request, EpisodeEvidence.model_validate(raw))
    assert aligned.start_ms == expected_start


def test_planning_windows_require_a_measured_cut_and_source_suspense():
    from auto_clip.editing.validation import suggest_adjacent_windows

    source, _ = inputs()
    data = source.model_dump()
    for item in data["items"]:
        evidence = item["evidence"]
        evidence["boundaries"]["shots"][0]["pts"]["end_pts"]["numerator"] = 90000
        evidence["timeline"]["streams"][0]["points"] = [
            {"original_pts": {"numerator": t, "denominator": 1},
             "normalized_pts": {"numerator": t, "denominator": 1}}
            for t in (0, 30000, 60000)
        ]
    windows = suggest_adjacent_windows(BundleEvidence.model_validate(data), BundleClipPolicy())
    assert [window["duration_ms"] for window in windows] == [150000, 120000]
    assert {window["ending_event"]["event_id"] for window in windows} == {"event-3"}
    assert windows[0]["segments"][0]["start_ms"] == 30000


def test_context_prelude_adds_real_dialogue_within_the_remaining_duration():
    from auto_clip.editing.validation import suggest_context_prelude

    bundle, _ = inputs()
    data = bundle.model_dump()
    raw = data["items"][0]["evidence"]
    raw["boundaries"]["shots"][0]["pts"]["end_pts"]["numerator"] = 90000
    raw["timeline"]["streams"][0]["points"] = [
        {"original_pts": {"numerator": t, "denominator": 1},
         "normalized_pts": {"numerator": t, "denominator": 1}}
        for t in (0, 20000, 30000, 60000)
    ]
    raw["events"]["events"][0]["end_ms"] = 20000
    raw["events"]["events"][0]["evidence"][0]["end_ms"] = 20000
    raw["transcript"] = {
        "words": [{"word_id": "w1", "start_ms": 12000, "end_ms": 14000,
                   "raw_text": "Yes", "display_text": "Yes", "confidence": 0.9,
                   "utterance_id": "u1"}],
        "utterances": [{"utterance_id": "u1", "start_ms": 12000, "end_ms": 14000,
                        "text": "Yes", "word_ids": ["w1"]}],
    }
    evidence = BundleEvidence.model_validate(data)
    existing = {"duration_ms": 120000, "segments": [
        {"episode_id": "ep-2", "source_hash": "a" * 64, "start_ms": 60000, "end_ms": 90000,
         "evidence_ids": ["event-3"]},
        {"episode_id": "ep-3", "source_hash": "b" * 64, "start_ms": 0, "end_ms": 90000,
         "evidence_ids": ["event-3"]},
    ]}
    extended = suggest_context_prelude(evidence, BundleClipPolicy(), existing)
    assert extended["duration_ms"] == 140000
    assert extended["has_prelude"]
    assert extended["segments"][0]["start_ms"] == 0
    assert extended["segments"][0]["end_ms"] == 20000
    assert suggest_context_prelude(
        evidence, BundleClipPolicy(), existing | {"duration_ms": 160000}
    ) is None


def test_real_vfr_multi_episode_cut_map_keeps_native_clocks(tmp_path):
    from auto_clip.editing.validation import validate_bundle_candidates

    deadline = datetime.now(UTC) + timedelta(minutes=5)
    policy = BundleClipPolicy()
    paths = [
        build_media(tmp_path / "ep2.mov", audio=False, duration=70),
        build_media(tmp_path / "ep3.mov", audio=False, duration=70, vfr=True, offset=True),
    ]
    media = [
        prepare_media(path, tmp_path / f"work{n}", policy, deadline) for n, path in enumerate(paths)
    ]
    boundaries = [detect_boundaries(item, deadline) for item in media]
    old_evidence, old_graph = inputs()
    old_hashes = ("a" * 64, "b" * 64)
    new_hashes = tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths)

    def relabel(value):
        text = json.dumps(value)
        for old, new in zip(old_hashes, new_hashes, strict=True):
            text = text.replace(old, new)
        return json.loads(text)

    data = relabel(old_evidence.model_dump(mode="json"))
    for n, (item, prepared, boundary) in enumerate(
        zip(data["items"], media, boundaries, strict=True)
    ):
        item["episode"]["asset"]["path"] = str(paths[n])
        item["episode"]["asset"]["size_bytes"] = paths[n].stat().st_size
        item["evidence"]["source_duration_ms"] = prepared.source.duration_ms
        item["evidence"]["timeline"] = prepared.timeline.model_dump(mode="json")
        item["evidence"]["boundaries"] = boundary.model_dump(mode="json")
        last = item["evidence"]["events"]["events"][2]
        last["end_ms"] = 69_000
        last["evidence"][0]["end_ms"] = 69_000
        data["bundle"]["episodes"][n] = item["episode"]
    data["bundle"]["bundle_hash"] = None
    evidence = BundleEvidence.model_validate(data)
    graph_data = relabel(old_graph.model_dump(mode="json"))
    graph_data["bundle_hash"] = evidence.bundle.bundle_hash
    graph = StoryGraph.model_validate(graph_data)
    proposal = relabel(
        candidate(
            evidence,
            segments=[
                (2, 0, 60_000, ["event-1", "event-2", "shot-1"]),
                (3, 0, 69_000, ["event-1", "event-2", "event-3", "shot-1"]),
            ],
        )
    )
    for support in proposal["quality"]["evidence"]:
        for place in support["locations"]:
            if place["evidence_id"] == "event-3":
                place["end_ms"] = 69_000
    proposal["bundle_hash"] = evidence.bundle.bundle_hash
    planned = BundleCandidateBatch(
        candidates=(BundleClipCandidate.model_validate(proposal | {"rank": 1}),)
    )
    validated = validate_bundle_candidates(planned, evidence, graph, policy)
    assert not validated.rejected, validated.rejected
    mapped = validated.valid[0].render_map.segments
    assert [(part.episode_id, part.output_start_ms, part.output_end_ms) for part in mapped] == [
        ("ep-2", 0, 60_000),
        ("ep-3", 60_000, 129_000),
    ]
    assert mapped[0].source_start_pts.numerator == 0
    assert mapped[1].source_start_pts.numerator > 0
