from dataclasses import replace

from auto_clip.editing.output_first import Observation, _planning_evidence
from auto_clip.enhanced.scenes import build_scenes
from auto_clip.enhanced.story import parse_intent
from auto_clip.enhanced.timing import audit_timing
from tests.unit.test_enhanced_story import episode


def test_suspect_cluster_and_long_last_note_never_create_edit_ids():
    raw = episode(1, (35000, 36500, "I need the contract now."), (43000, 45000, "Why?"))
    notes = tuple(Observation(start_ms=n * 1200, end_ms=(n + 1) * 1200, description="At work")
                  for n in range(4))
    for observations in (notes, notes + (
        Observation(start_ms=4800, end_ms=60000, description="A fight"),
    )):
        original = replace(raw, observations=observations)
        sources, report = audit_timing((original,))
        assert len(report["ep-1"]["excluded"]) == len(observations)
        assert not any(g.visual_ids for g in build_scenes(sources))
        assert "ep-1:v1" in _planning_evidence(original)["cut_bounds"]
        intent = parse_intent({"required": ["ep-1:v1", "ep-1:u2"], "ending": "ep-1:v3"}, sources)
        assert intent.required == ("ep-1:u2",) and intent.ending is None


def test_quote_conflict_does_not_renumber_other_visual_anchors():
    raw = episode(1, (40000, 43000, "Sign this business contract right now!"))
    original = replace(raw, observations=(
        Observation(start_ms=1000, end_ms=3000, description="He says sign this business contract right now"),
        Observation(start_ms=12000, end_ms=13500, description="Outdoors"),
    ))
    checked, report = audit_timing((original,))
    assert report["ep-1"]["excluded"]["ep-1:v1"]["speech_id"] == "ep-1:u1"
    assert set(_planning_evidence(checked[0])["cut_bounds"]) == {"ep-1:v2", "ep-1:u1"}
    assert _planning_evidence(checked[0])["observations"][0]["description"] == "Outdoors"


def test_separate_late_speech_witnesses_even_without_a_dense_cluster():
    raw = episode(1, (32000, 33000, "contract"), (41000, 42000, "doctor"),
                  (48000, 49000, "airport"))
    original = replace(raw, observations=tuple(
        Observation(start_ms=i * 6000, end_ms=i * 6000 + 1500, description=term)
        for i, term in enumerate(("contract", "doctor", "airport"))
    ))
    checked, report = audit_timing((original,))
    assert report["ep-1"]["late_witnesses"] == 3
    assert report["ep-1"]["excluded"]["ep-1:v3"]["reason"] == "speech_clock_conflict"
    assert len(checked[0].excluded) == 3
