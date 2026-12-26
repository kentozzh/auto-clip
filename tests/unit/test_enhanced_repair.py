from auto_clip.enhanced.contracts import CutIssue, Intent, Link
from auto_clip.enhanced.repair import inspect_candidates, try_repair, verify_change
from auto_clip.models import BundleClipPolicy
from tests.integration.test_enhanced_baseline import sample_sources
from tests.integration.test_enhanced_intent import make_base


def test_local_repair_changes_exactly_one_source_interval_and_keeps_original():
    policy = BundleClipPolicy()
    sources = sample_sources()
    base = make_base(sources, policy)
    link = CutIssue(segment=0, edge="last", kind="missing_effect", evidence="ep-1:v3")
    fixed = try_repair(base, [link], sources, policy)
    assert fixed.plan.duration_ms == 133000 and base.plan.duration_ms == 130000
    assert verify_change(base.plan, fixed.plan, 0)
    assert not verify_change(base.plan, fixed.plan, 1)
    assert not verify_change(fixed.plan, base.plan, 0)
    assert not try_repair(fixed, [link], sources, policy)
    for update in ({"confirmed": False}, {"evidence": "ep-2:v3"}, {"evidence": "ep-1:v1"},
                   {"evidence": None}, {"edge": "first"}):
        assert not try_repair(base, [link.model_copy(update=update)], sources, policy)
    for update in ({"anchors": ()}, {"repair_id": "reviewed"}):
        assert not try_repair(base.model_copy(update=update), [link], sources, policy)


def test_missing_response_rechecked_on_final_mapping():
    sources, policy = sample_sources(), BundleClipPolicy()
    base = make_base(sources, policy)
    intent = Intent(links=(Link(cause="ep-1:v2", effect="ep-1:v3"),))
    pool, issues, patches = inspect_candidates((base,), sources, intent, (), policy)
    assert len(pool) == 2 and patches[0]["new"] == "ep-1:v3"
    assert patches[0]["resolved"] == ["missing_effect"]
    assert not any(i.confirmed for i in issues[pool[1].plan.candidate_id])
    assert inspect_candidates((base,), sources, Intent(), (), policy)[0] == (base,)


def test_tight_budget_keeps_story_challenger_in_scoring():
    sources, policy = sample_sources(), BundleClipPolicy(max_candidates=2)
    base = make_base(sources, policy)
    intent = Intent(links=(Link(cause="ep-1:v2", effect="ep-1:v3"),))
    fixed = inspect_candidates((base,), sources, intent, (), policy)[0][1]
    challenger = fixed.model_copy(update={
        "plan": fixed.plan.model_copy(update={"candidate_id": "story-1"}), "origin": "enhanced",
    })
    pool, _, changes = inspect_candidates((base, challenger), sources, intent, (), policy)
    assert pool == (base, challenger)
    assert changes == []
