from dataclasses import replace

import pytest

from auto_clip.enhanced.contracts import Anchor, Candidate, Intent, Proposal
from auto_clip.enhanced.decisions import build_candidates, compile_option
from auto_clip.enhanced.duration import Bounds
from auto_clip.models import BundleClipPolicy
from tests.integration.test_enhanced_baseline import sample_sources
from tests.integration.test_enhanced_intent import make_base
from tests.unit.test_enhanced_story import episode
from tests.unit.test_output_first_edit import source


def run(n, last=2):
    return Anchor(first=f"ep-{n}:v1", last=f"ep-{n}:v{last}")


@pytest.mark.parametrize("protect", [False, True])
def test_shortens_only_by_dropping_optional_intermediate_runs(protect):
    a, b = sample_sources()
    sources = a, b, replace(source(3), observations=b.observations)
    policy = BundleClipPolicy()
    base = make_base(sources, policy)
    audit = {}
    intent = Intent(candidates=(Proposal(segments=(run(1), run(2), run(3))),),
                    required=("ep-2:v1",) if protect else ())
    pool = build_candidates((base,), intent, sources, policy, audit=audit)
    assert audit["remaining_ms"] == 50000
    assert audit["attempts"][0]["result"] == "over_budget"
    if protect:
        assert pool == (base,)
    else:
        assert len(pool) == 2 and pool[1].plan.duration_ms == 130000
        assert pool[1].anchors == (run(1), run(3))


def test_merge_overlap_and_reject_shorter_than_target():
    sources = sample_sources()
    assert Bounds(sources).estimate((run(1), run(1, 3), run(2))) == 133000
    policy = BundleClipPolicy()
    base = make_base(sources, policy)
    audit = {}
    intent = Intent(candidates=(Proposal(segments=(run(1), run(2, 1))),))
    assert build_candidates((base,), intent, sources, policy, audit=audit) == (base,)
    assert audit["attempts"][0]["result"] == "duration"


def test_insert_missing_spoken_scene_as_a_whole_without_touching_other_runs():
    a = sample_sources()[0]
    b = episode(2, (35000, 37000, "Will you explain?"), (38000, 40000, "Yes."))
    sources = a, b, replace(source(3), observations=a.observations)
    anchors = (run(1), run(3))
    policy = BundleClipPolicy()
    base = Candidate(plan=compile_option(anchors, sources, "a" * 64, policy, "b"), anchors=anchors)
    intent = Intent(required=("ep-2:u1",))
    pool = build_candidates((base,), intent, sources, policy)
    assert pool[1].anchors == (run(1), Anchor(first="ep-2:u1", last="ep-2:u2"), run(3))
    assert pool[1].plan.duration_ms == 135000
    assert build_candidates((base,), intent, sources, policy.model_copy(
        update={"max_segments": 2})) == (base,)
