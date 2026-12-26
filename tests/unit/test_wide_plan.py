from dataclasses import replace

import pytest
from pydantic import ValidationError

from auto_clip.editing.output_first import _cuts_from_plan
from auto_clip.enhanced.contracts import Anchor, Proposal
from auto_clip.enhanced.decisions import compile_option
from auto_clip.models import BundleClipPolicy, BundleRenderMap
from auto_clip.enhanced.wide import compile_wide, mapping, sync_handles
from tests.unit.test_enhanced_story import episode

_HASH = "a" * 64


def _inputs():
    rows = tuple((i * 8000 + 25, i * 8000 + 2950, "Complete line.") for i in range(6))
    sources = tuple(episode(i, *rows) for i in (1, 2))
    refs = (f"ep-{ep}:u{i}" for ep in (1, 2) for i in range(1, 7))
    return sources, tuple(Anchor(first=k, last=k) for k in refs)


def _policy(slots):
    return BundleClipPolicy().model_copy(update={"max_segments": slots})


@pytest.mark.parametrize("slots", [10, 12])
def test_offline_map_preserves_pts_and_all_story_links_without_widening_production(slots):
    sources, anchors = _inputs()
    plan = compile_wide(anchors[:slots], sources, _HASH, _policy(slots), "wide")
    assert len(plan.render_map.segments) == slots
    assert len(plan.story.transitions) == slots - 1
    assert len(plan.story.coverage(plan.render_map.segments)) == slots
    assert plan.duration_ms == slots * 3000
    ordinary = compile_option(anchors[:8], sources, _HASH, BundleClipPolicy(), "ordinary")
    assert plan.render_map.segments[:8] == ordinary.render_map.segments
    cuts = _cuts_from_plan(plan, sources)
    assert mapping(cuts, "wide", _HASH, plan.story) == plan
    cuts[6] = replace(cuts[6], start=cuts[6].start + 1)
    with pytest.raises(ValueError, match="not fully included"):
        mapping(cuts, "wide", _HASH, plan.story)
    with pytest.raises(ValidationError):
        BundleRenderMap(segments=plan.render_map.segments)
    with pytest.raises(ValidationError):
        Proposal(segments=anchors[:slots])
    with pytest.raises(ValidationError):
        BundleClipPolicy(max_segments=slots)


def test_rejects_unknown_cross_episode_overlap_and_backtracking_even_at_batch_seam():
    sources, anchors = _inputs()
    for bad in (
        anchors[:6], anchors[::-1], anchors[:6] + anchors[5:10],
        anchors[:6] + (Anchor(first="ep-2:u1", last="ep-2:u2", setup="ep-1:u1"),),
        anchors[:6] + (Anchor(first="ep-2:u1", last="ep-2:unknown"),),
        anchors[:6] + (Anchor(first="ep-2:u3", last="ep-2:u1"),),
    ):
        assert compile_wide(bad, sources, _HASH, _policy(12), "wide") is None
    assert compile_wide(anchors, sources, _HASH, _policy(10), "wide") is None
    assert compile_wide(anchors, sources, _HASH, BundleClipPolicy(), "wide") is None


def test_wide_never_shortens_an_over_budget_plan():
    sources = tuple(episode(ep, (0, 46000, "Complete line.")) for ep in range(1, 5))
    refs = (f"ep-{ep}:u1" for ep in range(1, 5))
    anchors = tuple(Anchor(first=k, last=k) for k in refs)
    assert compile_wide(anchors, sources, _HASH, _policy(12), "wide") is None


def test_sync_only_returns_available_handles_and_keeps_the_name_entry():
    sources, anchors = _inputs()
    raw = compile_wide(anchors, sources, _HASH, _policy(12), "wide")
    cuts = _cuts_from_plan(raw, sources)
    cuts[1] = replace(cuts[1], start=cuts[1].start - 2)
    first_ms = cuts[1].axis.ms[cuts[1].start]
    polished = mapping(cuts, "wide", _HASH, raw.story)
    audit = {"joins": [{"after_segment": 1, "beat": "address_entry", "after_ms": 660,
                        "incoming_ms": 100, "outgoing_ms": 0}]}
    aligned = sync_handles(raw, polished, sources, audit)
    assert aligned.render_map.segments[1].source_start_ms == first_ms
    assert aligned.story == raw.story and len(audit["sync"]) == 12
    assert aligned == polished
