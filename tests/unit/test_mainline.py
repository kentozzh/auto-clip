from auto_clip.enhanced.contracts import Intent
from auto_clip.enhanced.decisions import build_candidates
from auto_clip.enhanced.exchanges import Exchanges
from auto_clip.enhanced.mainline import Mainline
from auto_clip.models import BundleClipPolicy
from tests.integration.test_enhanced_baseline import sample_sources
from tests.integration.test_enhanced_intent import make_base
from tests.unit.test_enhanced_story import episode


def fixture():
    sources = (*sample_sources(), episode(
        3, (2000, 4500, "You know the rules."), (5000, 7000, "Really?"),
        (7200, 9500, "Give me the file."), (9800, 12000, "Here it is."),
        (12300, 15400, "Have a nice day."), (25000, 28000, "Where is the money?"),
        (28300, 31000, "I paid it back.")))
    policy = BundleClipPolicy()
    intent = Intent(required=("ep-3:u3", "ep-3:u4", "ep-3:u6", "ep-3:u7"),
                    redundant=("ep-3:u1", "ep-3:u5"))
    base = make_base(sources, policy)
    arcs = Exchanges(sources, intent)
    return sources, base, arcs, policy


def test_only_whole_cited_beats_earn_a_completed_scene():
    sources, base, arcs, _ = fixture()
    planner = Mainline(sources, base, arcs)
    assert planner._marks({"ep-3:u3", "ep-3:u6"}) == (0, 2)
    assert planner._marks({"ep-3:u3", "ep-3:u4"}) == (1, 2)
    group = planner.blocks[0]
    full, compact = [choice for choice in planner._choices(group) if choice]
    # The preceding question stays attached to the condensed exchange.
    assert len(full) == 5 and compact == ("ep-3:u2", "ep-3:u3", "ep-3:u4")


def test_unavailable_visual_baseline_is_left_to_existing_planner():
    sources, base, arcs, policy = fixture()
    planner = Mainline(sources, base, arcs)
    audit = {}
    opts = build_candidates((base,), arcs.intent, sources, policy, exchanges=arcs,
                            mainline=planner, audit=audit)
    assert opts[0] == base
    assert not any(o.plan.candidate_id.startswith("story-") for o in opts)
    assert audit["mainline"]["reason"] == "no_safe_compaction"
    assert build_candidates((base,), arcs.intent, sources, policy.model_copy(
        update={"max_candidates": 1}), exchanges=arcs, mainline=planner) == (base,)
