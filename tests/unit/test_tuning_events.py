from dataclasses import replace

from auto_clip.editing.output_first import Observation
from auto_clip.enhanced.contracts import Anchor, Candidate, Intent
from auto_clip.enhanced.decisions import compile_option
from auto_clip.enhanced.ranking import select_best
from auto_clip.enhanced.timing import audit_timing
from auto_clip.models import BundleClipPolicy
from tests.integration.test_enhanced_baseline import sample_sources
from tests.unit.test_enhanced_story import episode


def _candidate(sources, *anchors):
    plan = compile_option(anchors, sources, "a" * 64, BundleClipPolicy(), "new")
    return Candidate(anchors=anchors, plan=plan, origin="enhanced")


def test_score_cannot_trade_one_retained_required_anchor_for_two():
    sources = sample_sources()
    base = _candidate(sources, Anchor(first="ep-1:v1", last="ep-1:v1"),
                      Anchor(first="ep-2:v1", last="ep-2:v2"))
    base = base.model_copy(update={"plan": base.plan.model_copy(update={"candidate_id": "original"})})
    edited = _candidate(sources, Anchor(first="ep-1:v1", last="ep-1:v3"),
                        Anchor(first="ep-2:v2", last="ep-2:v3"))
    intent = Intent(required=("ep-1:v3", "ep-2:v3", "ep-2:v1"))
    decision = select_best((base, edited), {"original": (), "new": ()}, sources, intent)
    assert decision.selected == base and decision.blocked == {"new": ("ep-2:v1",)}


def test_a_higher_score_cannot_erase_spoken_scene_when_visual_clock_is_bad():
    a = sample_sources()[0]
    b = episode(2, (500, 1500, "Enter."), (10000, 13000, "I can explain."),
                (42000, 44000, "Where is the money?"), (45000, 47000, "I have none."),
                (53000, 59000, "Go away."))
    b = replace(b, observations=tuple(
        Observation(start_ms=i * 900, end_ms=(i + 1) * 900, description="A fight")
        for i in range(4)
    ))
    sources, _ = audit_timing((a, b))
    opening = Anchor(first="ep-1:v1", last="ep-1:v2")
    base = _candidate(sources, opening, Anchor(first="ep-2:u1", last="ep-2:u5"))
    edited = _candidate(sources, Anchor(first="ep-1:v1", last="ep-1:v3"),
                        Anchor(first="ep-2:u1", last="ep-2:u2"))
    from auto_clip.enhanced.event_review import CriticalEvents

    guard = CriticalEvents(base.plan, sources, Intent(required=("ep-1:v3",)))
    lost, _ = guard.assess(edited.plan)
    assert lost == ("ep-2:u3", "ep-2:u4")
