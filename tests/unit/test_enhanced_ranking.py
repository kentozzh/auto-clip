from auto_clip.enhanced.contracts import CutContext, CutIssue, Intent, Link
from auto_clip.enhanced.ranking import select_best
from auto_clip.enhanced.repair import inspect_candidates
from auto_clip.models import BundleClipPolicy
from tests.integration.test_enhanced_baseline import sample_sources
from tests.integration.test_enhanced_intent import make_base


def pair():
    sources, policy = sample_sources(), BundleClipPolicy()
    base = make_base(sources, policy)
    intent = Intent(links=(Link(cause="ep-1:v2", effect="ep-1:v3"),))
    pool, issues, _ = inspect_candidates((base,), sources, intent, (), policy)
    return pool, issues, sources, intent


def test_cause_effect_gain_beats_base_and_counts_only_native_mapping_changes():
    result = select_best(*pair())
    assert result.selected.origin == "repair"
    assert result.changed_segments == (1,)
    assert result.reason == "links"


def test_more_seconds_and_missing_evidence_are_not_quality_gains():
    pool, issues, sources, _ = pair()
    key = pool[0].plan.candidate_id
    issues[key] = (CutIssue(kind="jump_cut", segment=0, edge="last", confirmed=False),)
    result = select_best(pool, issues, sources, Intent())
    assert result.selected == pool[0] and result.reason == "no_gain"
    assert result.changed_segments == ()


def test_partial_probe_cannot_reward_the_unobserved_candidate():
    pool, issues, sources, _ = pair()
    key = pool[0].plan.candidate_id
    issues[key] = (CutIssue(kind="cut_action", segment=0, edge="last"),)
    contexts = [
        CutContext(episode_id=p.episode_id, ms=ms)
        for candidate in pool for p in candidate.plan.render_map.segments
        for ms in (p.source_start_ms, p.source_end_ms)
    ]
    assert select_best(pool, issues, sources, Intent(), contexts).reason == "continuity"
    contexts[5] = contexts[5].model_copy(update={"errors": ("signals_unavailable",)})
    assert select_best(pool, issues, sources, Intent(), contexts).selected == pool[0]


def test_confirmed_cut_word_overrides_story_gain_and_short_selection_is_rejected():
    pool, issues, sources, intent = pair()
    key = pool[1].plan.candidate_id
    issues[key] = (CutIssue(kind="split_dialogue", segment=0, edge="first"),)
    assert select_best(pool, issues, sources, intent).selected == pool[0]
    issues[key] = ()
    mapping = pool[1].plan.render_map
    last = mapping.segments[-1].model_copy(update={"output_end_ms": 118000})
    short = mapping.model_copy(update={"segments": (*mapping.segments[:-1], last)})
    for update in ({"render_map": short}, {"bundle_hash": "f" * 64}, {"story": None}):
        bad = pool[1].model_copy(update={"plan": pool[1].plan.model_copy(update=update)})
        result = select_best((pool[0], bad), issues, sources, intent)
        assert result.selected == pool[0] and key not in result.scores
