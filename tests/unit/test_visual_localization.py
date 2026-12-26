from dataclasses import replace

import pytest

from auto_clip.editing.output_first import Observation, _planning_evidence
from auto_clip.enhanced import frame_ocr
from auto_clip.enhanced.dialogue import align
from auto_clip.enhanced.localization import confirmed_ids, locate
from auto_clip.enhanced.scenes import build_scenes
from auto_clip.enhanced.timing import audit_timing
from tests.unit.test_enhanced_story import episode


def _inputs(*other, descriptions=("A driver opens the secret document.",)):
    source = episode(1, (34000, 36000, "Show the secret document now."), *other)
    notes = tuple(Observation(start_ms=i * 500, end_ms=i * 500 + 500, description=text)
                  for i, text in enumerate((*descriptions, *(["At work"] * 6))))
    return audit_timing((replace(source, observations=notes),))[0]


def test_verified_speech_is_selectable_without_reinstating_the_bad_visual_id(monkeypatch):
    sources = _inputs()

    def probe(items, points, **kwargs):
        assert items == sources and points == (("ep-1", 35000),)
        return {points[0]: (35020, (("the secret document", .97),))}

    monkeypatch.setattr(frame_ocr, "read_frames", probe)
    audit = locate(sources, (), deadline_at=None)
    assert confirmed_ids(audit) == ("ep-1:u1",)
    row = audit["ep-1:v1"]
    assert (row["raw_ms"], row["speech_ms"], row["pts_ms"]) == ([0, 500], [34000, 36000], 35020)
    scene, = build_scenes(sources, (), confirmed_ids(audit))
    assert scene.caption_confirmed_ids == ("ep-1:u1",)
    assert scene.visual_ids == () and not scene.context
    assert set(_planning_evidence(sources[0])["cut_bounds"]) == {"ep-1:u1"}


@pytest.mark.parametrize(("caption", "state"), [
    ("The secret document", "confirmed"), ("totally unrelated text", "subtitle_conflict"),
])
def test_consistent_track_precedes_ocr_and_conflict_cannot_be_overridden(monkeypatch, caption, state):
    sources = _inputs()
    lines = align(sources[0], [(34200, 35400, caption)], "subtitle_track")
    monkeypatch.setattr(frame_ocr, "read_frames", lambda *a, **k: pytest.fail("unnecessary OCR"))
    row = locate(sources, lines, deadline_at=None)["ep-1:v1"]
    assert row["status"] == state
    if state == "confirmed":
        assert row["origin"] == "subtitle_track"


@pytest.mark.parametrize("frames", [
    {}, {("ep-1", 35000): (35000, (("secret document", .89),))},
    {("ep-1", 35000): (36400, (("secret document", .999),))},
    {("ep-1", 35000): (35000, (("secret", .95), ("show the", .99)))},
])
def test_insufficient_samples_remain_quarantined(monkeypatch, frames):
    monkeypatch.setattr(frame_ocr, "read_frames", lambda *a, **k: frames)
    assert not confirmed_ids(locate(_inputs(), (), deadline_at=None))


def test_same_phrase_at_two_positions_or_recap_in_reverse_order(monkeypatch):
    monkeypatch.setattr(frame_ocr, "read_frames", lambda *a, **k: {})
    repeated = _inputs((44000, 46000, "Show the secret document now."))
    assert locate(repeated, (), deadline_at=None)["ep-1:v1"]["status"] == "no_unique_cue"
    reversed_order = _inputs((44000, 46000, "Massive gambling debts"),
                             descriptions=("Gambling debts", "Secret document"))
    assert locate(reversed_order, (), deadline_at=None)["ep-1:v1"]["status"] == "order_conflict"
    assert locate((episode(1, (1000, 2000, "Secret document")),), (), deadline_at=None) == {}
