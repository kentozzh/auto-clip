"""A supported exchange may append a new episode. A token appearance cannot."""

import pytest

from auto_clip.enhanced.contracts import Intent, Link
from auto_clip.enhanced.decisions import build_candidates
from auto_clip.enhanced.duration import Bounds
from auto_clip.enhanced.exchanges import Exchanges
from auto_clip.enhanced.ranking import select_best
from auto_clip.enhanced.repair import inspect_candidates
from auto_clip.models import BundleClipPolicy
from tests.integration.test_enhanced_baseline import sample_sources
from tests.integration.test_enhanced_intent import make_base
from tests.unit.test_enhanced_story import episode


def _choose(sources, intent, *, confirmed=(), slots=8):
    policy = BundleClipPolicy().model_copy(update={"max_segments": slots})
    base = make_base(sources, policy)
    audit = {}
    arcs = Exchanges(sources, intent, confirmed)
    opts = build_candidates((base,), intent, sources, policy, audit=audit, exchanges=arcs)
    pool, findings, _ = inspect_candidates(opts, sources, intent, (), policy)
    win = select_best(pool, findings, sources, intent, confirmed=confirmed, exchanges=arcs)
    return win, audit, arcs.report(win.selected.plan)


def _scene(i):
    return episode(i, (20000, 23000, "Where is the original?"),
                   (23800, 26000, "It is at the bank."))


def test_corroboration_changes_the_edit_and_is_verified_as_spoken_evidence():
    sources = (*sample_sources(), _scene(3))
    before, _, _ = _choose(sources, Intent())
    assert not before.changed_segments
    after, audit, report = _choose(sources, Intent(), confirmed=("ep-3:u2",))
    assert audit["attempts"][0]["method"] == "cross_episode"
    assert report["episodes"] == ["ep-3"]
    assert after.changed_segments == (3,) and after.reason == "episode_coverage"
    assert {"ep-3:u1", "ep-3:u2"} <= set(after.review_ids)
    assert after.selected.plan.duration_ms == 136000


def test_combine_two_new_episodes_under_one_shared_budget():
    sources = (*sample_sources(), _scene(3), _scene(4))
    intent = Intent(links=(Link(cause="ep-3:u2", effect="ep-4:u1"),))
    win, _, report = _choose(sources, intent)
    assert report["episodes"] == ["ep-3", "ep-4"]
    assert win.selected.plan.duration_ms == 142000
    assert win.changed_segments == (3, 4)
    assert not _choose(sources, intent, slots=2)[0].changed_segments


@pytest.mark.parametrize("extra", [
    episode(3, (21000, 28000, "A single long sentence.")),
    episode(3, (21000, 21500, "An incomplete fragment."), (21800, 22100, "Yes.")),
    episode(3, (21000, 24000, "A short exchange."), (25000, 27000, "Yes.")),
])
def test_no_single_line_or_micro_scene_to_pad_coverage(extra):
    win, _, report = _choose((*sample_sources(), extra), Intent(required=("ep-3:u1",)))
    assert not win.changed_segments and not report["episodes"]


def test_no_credit_for_a_scene_split_across_different_runs():
    sources = (*sample_sources(), _scene(3))
    win, _, _ = _choose(sources, Intent(required=("ep-3:u2",)))
    plan = win.selected.plan
    ending = plan.render_map.segments[-1]
    spans = (*plan.render_map.segments[:-1], ending.model_copy(update={"source_end_ms": 23000}),
             ending.model_copy(update={"source_start_ms": 23800}))
    broken = plan.model_copy(update={
        "render_map": plan.render_map.model_copy(update={"segments": spans}),
    })
    assert not Exchanges(sources, Intent(required=("ep-3:u2",))).report(broken)["episodes"]


def test_tiny_final_word_cannot_be_the_cut_or_the_only_reason_for_credit():
    first = ((12000, 13500, "They found a report."),
             (14000, 16200, "I can explain it."), (16400, 16460, "What?"))
    intent = Intent(required=("ep-3:u1",))
    no_context = (*sample_sources(), episode(3, *first))
    assert not _choose(no_context, intent)[0].changed_segments
    source = episode(3, *first, (19600, 21000, "I can't believe it."),
                     (21800, 23300, "Show it to me."))
    win, _, report = _choose((*sample_sources(), source), intent)
    assert report["exchanges"][0]["last"] == "ep-3:u5"
    # The 1/1024 timebase rounds the final frame up past the ASR boundary.
    expected = Bounds((source,)).cuts["ep-3:u5"][1]
    assert win.selected.plan.render_map.segments[-1].source_end_ms == expected >= 23300


def test_new_scene_opening_without_its_reply_is_an_isolated_tail():
    sources = (*sample_sources(), _scene(3))
    intent = Intent(required=("ep-3:u1",))
    win, _, original = _choose(sources, intent)
    plan = win.selected.plan
    last = plan.render_map.segments[-1].model_copy(update={"source_end_ms": 23000})
    shorter = plan.render_map.model_copy(update={"segments": (*plan.render_map.segments[:-1], last)})
    report = Exchanges(sources, intent).report(plan.model_copy(update={"render_map": shorter}))
    assert not original["isolated_tail"]
    assert report["isolated_tail"] and report["episodes"] == []
