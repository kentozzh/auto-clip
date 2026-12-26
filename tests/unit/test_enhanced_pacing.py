import pytest

from auto_clip.enhanced.contracts import Anchor, Candidate, CutContext, Decision, Intent
from auto_clip.enhanced.decisions import compile_option
from auto_clip.enhanced.exchanges import Exchanges
from auto_clip.enhanced.mainline import Mainline
from auto_clip.enhanced.pacing import pace, restored_ids, review_restored
from auto_clip.enhanced.transitions import smooth
from auto_clip.models import BundleClipPolicy
from tests.unit.test_enhanced_story import candidate, episode


def _scene(alarm="Somebody help!", redundant=()):
    sources = (
        episode(1, (1200, 3700, "Listen to the instructions."), (4000, 6100, "I will.")),
        episode(2, (1000, 3800, "I sent the wrong voice message."),
                (3950, 5200, "We'll talk later."), (43000, 47500, "Who is there?"),
                (48000, 49000, alarm), (54000, 56000, "What do you want?"),
                (56500, 59000, "Tell me about that recording.")),
    )
    policy = BundleClipPolicy()
    anchors = (Anchor(first="ep-1:u1", last="ep-1:u2"), Anchor(first="ep-2:u1", last="ep-2:u2"),
               Anchor(first="ep-2:u5", last="ep-2:u6"))
    plan = compile_option(anchors, sources, "a" * 64, policy, "story-1")
    item = Candidate(plan=plan, anchors=anchors, origin="enhanced")
    base = candidate(sources)
    arcs = Exchanges(sources, Intent(required=("ep-2:u1",), redundant=redundant))
    planner = Mainline(sources, base, arcs)
    return sources, policy, base, item, planner


def test_recover_distress_leading_into_the_final_exchange_and_review_the_added_dialogue():
    sources, policy, base, item, planner = _scene()
    audit = {}
    choices = pace((base, item), sources, policy, planner, audit)
    assert len(choices) == 2 and choices[0] is base
    assert choices[1].anchors[-1].first == "ep-2:u3"
    assert planner.describe(choices[1].plan)["ending"]["score"] == 2
    decision = Decision(selected=choices[1], changed_segments=(1,), scores={}, reason="story_focus")
    assert set(review_restored(decision, audit).review_ids) == {"ep-2:u3", "ep-2:u4"}


def test_verified_repair_carries_interior_dialogue_to_delivery():
    _, _, _, item, _ = _scene()
    plan = item.plan.model_copy(update={"candidate_id": "story-1-fix"})
    repaired = item.model_copy(update={"origin": "repair", "plan": plan})
    selection = Decision(selected=repaired, changed_segments=(2,), scores={}, reason="story_focus")
    audit = {"story-1": {"operations": [{"dialogue_ids": ["a", "b", "c"]}]}}
    assert restored_ids(selection, audit) == {"a", "b", "c"}
    assert review_restored(selection, audit).review_ids == ("a", "b", "c")
    other = selection.model_copy(update={"selected": repaired.model_copy(update={"origin": "alternate"})})
    assert not restored_ids(other, audit)


@pytest.mark.parametrize("alarm,excluded", [
    ("Nothing is wrong.", ()), ("Help!", ("ep-2:u3",)),
])
def test_neutral_or_redundant_speech_does_not_force_additions(alarm, excluded):
    sources, policy, base, item, planner = _scene(alarm, excluded)
    assert pace((base, item), sources, policy, planner, {}) == (base, item)


def test_short_hold_requires_extended_probe_and_stops_at_shot():
    sources = (
        episode(1, (1000, 2000, "Who is there?"), (4200, 7000, "I am inside.")),
        episode(2, (1000, 2100, "Unseen."), (12500, 14300, "Go away!")),
    )
    raw = candidate(sources).plan
    second = raw.render_map.segments[1]
    probe = CutContext(episode_id="ep-2", ms=second.source_start_ms)
    default, _ = smooth(raw, sources, (probe,), pacing=True, transitions=False)
    assert raw == default
    full = probe.model_copy(update={"radius_ms": 1600})
    extended, _ = smooth(raw, sources, (full,), pacing=True, transitions=False)
    last = extended.render_map.segments[1]
    assert 3000 <= last.source_end_ms - last.source_start_ms <= 3080
    blocked, _ = smooth(raw, sources, (full.model_copy(update={"shot_ms": (12000,)}),),
                        pacing=True, transitions=False)
    assert blocked.render_map.segments[1].source_start_ms >= 12000
