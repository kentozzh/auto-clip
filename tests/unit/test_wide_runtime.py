import pytest
from pydantic import ValidationError

from auto_clip.editing.output_first import EditPlan
from auto_clip.enhanced.contracts import Candidate, Decision
from auto_clip.enhanced.wide import (
    compile_wide,
    load_clip,
    load_decision,
    load_plan,
    load_render_map,
)
from auto_clip.models import BundleRenderedClip, MediaRef
from tests.unit.test_wide_plan import _HASH, _inputs, _policy


def _decision(slots=12):
    sources, anchors = _inputs()
    anchors = anchors[:slots]
    plan = compile_wide(anchors, sources, _HASH, _policy(slots), "story-1")
    return Decision(
        selected=Candidate(plan=plan, anchors=anchors, origin="enhanced"),
        reason="episode_coverage", scores={}, changed_segments=(1,),
        review_ids=tuple(ref.evidence_id for ref in plan.story.retained),
    )


def _clip(plan):
    media = MediaRef(path="study.mp4", sha256="b" * 64, mime_type="video/mp4", kind="video")
    return BundleRenderedClip(
        candidate_id=plan.candidate_id, bundle_hash=plan.bundle_hash, media=media,
        render_map=plan.render_map, duration_ms=plan.duration_ms, render_attempt=2,
    )


@pytest.mark.parametrize("slots", [7, 8, 9, 10, 11, 12])
def test_restore_checkpoints_without_changing_ordinary_contracts(slots):
    decision = _decision(slots)
    plan = decision.selected.plan
    clip = _clip(plan)
    assert load_decision(decision.model_dump(mode="json")) == decision
    assert load_plan(plan.model_dump(mode="json")) == plan
    assert load_render_map(plan.render_map.model_dump(mode="json")) == plan.render_map
    assert load_clip(clip.model_dump(mode="json")) == clip
    if slots > 8:
        with pytest.raises(ValidationError):
            EditPlan.model_validate(plan.model_dump(mode="json"))
        with pytest.raises(ValidationError):
            BundleRenderedClip.model_validate(clip.model_dump(mode="json"))


def test_respect_smaller_custom_segment_limit():
    sources, anchors = _inputs()
    assert compile_wide(anchors[:8], sources, _HASH, _policy(7), "story-1") is None
    assert compile_wide(anchors[:7], sources, _HASH, _policy(7), "story-1") is not None
    assert compile_wide(anchors, sources, _HASH, _policy(13), "story-1") is None


def test_explicit_setup_before_first_line_is_the_story_entry():
    sources, anchors = _inputs()
    changed = anchors[1].model_copy(update={"setup": anchors[0].first})
    anchors = (changed, *anchors[2:])
    plan = compile_wide(anchors, sources, _HASH, _policy(11), "story-1")
    assert plan.story.opening.evidence_id == anchors[0].setup
    item = Candidate(plan=plan, anchors=anchors, origin="enhanced")
    decision = Decision(selected=item, reason="test", scores={},
                        review_ids=tuple(span.evidence_id for span in plan.story.retained))
    assert load_decision(decision.model_dump(mode="json")) == decision


def test_enhanced_render_cache_hands_the_shared_renderer_a_validated_map(monkeypatch):
    from auto_clip.jobs.cache import CacheStore
    from auto_clip.jobs.enhanced_delivery import _RenderCache

    cache = object.__new__(_RenderCache)
    cache.job_id = "trial"
    clip = _clip(_decision().selected.plan)
    payload = clip.model_dump(mode="json")
    monkeypatch.setattr(CacheStore, "get", lambda *a, **kw: payload)
    hit = cache.get("output-render", "key")
    assert BundleRenderedClip.model_validate(hit) == clip
    del payload["render_map"]
    with pytest.raises(ValueError):
        cache.get("output-render", "key")


def test_frame_rounding_budget_applies_to_cached_segments_too():
    data = _decision().selected.plan.render_map.model_dump(mode="json")
    # 12 intervals total 179,988 ms, but round up to 5,406 frames.
    offset = 0
    for i, part in enumerate(data["segments"]):
        start = (i % 6) * 18000
        duration = 15001 if i % 2 else 14997
        part.update(source_start_ms=start, source_end_ms=start + duration,
                    source_start_pts={"numerator": start, "denominator": 1},
                    source_end_pts={"numerator": start + duration, "denominator": 1},
                    source_time_base={"numerator": 1, "denominator": 1000},
                    output_start_ms=offset, output_end_ms=offset + duration)
        offset += duration
    with pytest.raises(ValueError, match="frame budget"):
        load_render_map(data)


@pytest.mark.parametrize("failure", ["missing", "link", "span", "anchor", "count", "review"])
def test_rejects_incomplete_or_wrong_evidence(failure):
    data = _decision().model_dump(mode="json")
    item = data["selected"]
    story = item["plan"]["story"]
    if failure == "missing":
        item["plan"]["story"] = None
    elif failure == "link":
        story["transitions"].pop()
    elif failure == "span":
        story["retained"][4]["start_ms"] += 1
    elif failure == "anchor":
        item["anchors"][0]["last"] = item["anchors"][1]["last"]
    elif failure == "count":
        item["anchors"].pop()
    elif failure == "review":
        data["review_ids"].pop()
    with pytest.raises(ValueError):
        load_decision(data)


@pytest.mark.parametrize("failure", ["time", "hash", "index", "pts", "duration", "kind", "width"])
def test_rejects_inconsistent_wide_cache(failure):
    data = _clip(_decision().selected.plan).model_dump(mode="json")
    parts = data["render_map"]["segments"]
    last = parts[-1]
    if failure == "time":
        last["output_start_ms"] += 1
        last["output_end_ms"] += 1
    elif failure == "hash":
        last["source_hash"] = "e" * 64
    elif failure == "index":
        last["episode_index"] += 1
    elif failure == "pts":
        for edge in ("source_start_pts", "source_end_pts"):
            last[edge]["numerator"] += 1024 * last[edge]["denominator"]
    elif failure == "duration":
        data["duration_ms"] += 1
    elif failure == "kind":
        data["media"]["kind"] = "audio"
    elif failure == "width":
        parts.append(last)
    with pytest.raises(ValueError):
        load_clip(data)
