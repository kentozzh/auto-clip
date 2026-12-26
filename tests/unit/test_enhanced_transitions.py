from types import SimpleNamespace

import pytest

from auto_clip.enhanced import transitions
from auto_clip.enhanced.contracts import CutContext, DialogueEvidence, Intent
from auto_clip.enhanced.exchanges import Exchanges
from auto_clip.enhanced.mainline import Mainline
from tests.unit.test_enhanced_story import candidate, episode


def _inputs():
    sources = (
        episode(1, (1000, 2000, "Is that true?"), (3000, 5000, "He saw the report."),
                (5100, 7200, "Omitted line.")),
        episode(2, (2000, 3000, "Omitted."), (5000, 9100, "We must act now.")),
    )
    base = candidate(sources)
    pts = (CutContext(episode_id="ep-1", ms=5000), CutContext(episode_id="ep-2", ms=5000))
    return sources, base, pts


def test_join_uses_original_frames_and_stops_at_adjacent_speech_and_shot():
    sources, base, pts = _inputs()
    ticks = sources[1].frame_axis.ms
    shot = ticks[ticks.index(5000) - 1]
    result, marks = transitions.smooth(base.plan, sources, (pts[0], pts[1].model_copy(
        update={"shot_ms": (shot,)})))
    left, right = result.render_map.segments
    assert (left.source_end_ms, right.source_start_ms) == (5100, shot)
    assert marks[0]["after_ms"] == 5100 - shot
    assert left.output_end_ms == right.output_start_ms
    assert result.story == base.plan.story
    assert result.story.coverage(result.render_map.segments)
    assert base.plan.render_map.segments[0].source_end_ms == 5000


def test_emotional_targets_change_only_available_handles():
    sources, base, pts = _inputs()
    short, fast = transitions.smooth(base.plan, sources, pts, targets={0: {"target_ms": 160}})
    long, held = transitions.smooth(base.plan, sources, pts, targets={0: {"target_ms": 440}})
    assert held[0]["after_ms"] > fast[0]["after_ms"] and short.duration_ms < long.duration_ms
    assert long.render_map.segments[0].source_end_ms <= 5100
    assert long.story == short.story == base.plan.story
    assert transitions.smooth(base.plan, sources, (), targets={0: {"target_ms": 440}})[0] == base.plan


@pytest.mark.parametrize("failure", ["missing", "shot", "unavailable", "subtitle", "cap"])
def test_no_unobserved_or_unsafe_extension(failure, monkeypatch):
    sources, base, pts = _inputs()
    if failure == "missing":
        pts = ()
    if failure == "shot":
        pts = [p.model_copy(update={"shot_ms": (5000,)}) for p in pts]
    if failure == "unavailable":
        pts = [p.model_copy(update={"errors": ("signals_unavailable",)}) for p in pts]
    if failure == "subtitle":
        pts = [p.model_copy(update={"dialogue": (DialogueEvidence(
            episode_id=p.episode_id, start_ms=4930, end_ms=5200, text="Do not cut.",
            sources=("subtitle_track",), alignment="conflict",
        ),)}) for p in pts]
    if failure == "cap":
        monkeypatch.setattr(transitions, "MAX_MS", base.plan.duration_ms + 150)
    result, marks = transitions.smooth(base.plan, sources, pts)
    assert result == base.plan
    assert marks[0]["after_ms"] == 0


def test_base_is_never_polished_without_a_winning_change():
    from auto_clip.enhanced.contracts import Decision
    sources, base, pts = _inputs()
    planner = Mainline(sources, base, Exchanges(sources, Intent()))
    raw = Decision(selected=base, scores={}, reason="no_gain")
    assert transitions.refine(raw, base, sources, pts, planner, {}) is raw


def test_added_source_frames_must_not_cut_into_cited_picture_action():
    sources, base, pts = _inputs()
    result, _ = transitions.smooth(base.plan, sources, pts)
    guard = SimpleNamespace(
        required={"ep-1:v1"}, extras=set(), links=[],
        evidence={"ep-1:v1": SimpleNamespace(episode_id="ep-1", start_ms=5040, end_ms=5600)},
    )
    assert transitions._new_action_cut(base.plan, result, guard)
    assert not transitions._new_action_cut(base.plan, base.plan, guard)
    guard.evidence["ep-1:v1"].end_ms = 5100
    assert not transitions._new_action_cut(base.plan, result, guard)
