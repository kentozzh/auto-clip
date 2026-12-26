from dataclasses import replace

from auto_clip.editing.output_first import Observation, compile_edits
from auto_clip.enhanced.contracts import (
    Candidate,
    CutContext,
    CutIssue,
    DialogueEvidence,
    Intent,
    Link,
)
from auto_clip.enhanced.diagnostics import diagnose
from auto_clip.enhanced.story import local_intent
from auto_clip.models import MsInterval
from tests.unit.test_enhanced_story import candidate, episode


def exchange():
    return (
        episode(1, (2000, 3000, "Look."), (57000, 59600, "Tell me right now!")),
        episode(2, (6000, 8000, "Wait, I can explain."), (9500, 11000, "His house.")),
    )


def test_missing_reply_at_entry_and_tail_is_addressed_to_actual_segment():
    sources = exchange()
    plan = candidate(sources)
    intent = local_intent(sources, plan)
    assert CutIssue(segment=1, edge="first", evidence="ep-2:u1", kind="missing_effect") in (
        diagnose(plan, sources, intent)
    )
    assert not diagnose(candidate(sources, "ep-2:u1"), sources, intent)
    tail = episode(1, (2000, 3000, "Look."), (5000, 5900, "Will you stay?"), (6100, 7200, "Yes."))
    sources = (tail, sources[1])
    plan = candidate(sources)
    assert CutIssue(segment=0, edge="last", evidence="ep-1:u3", kind="missing_effect") in (
        diagnose(plan, sources, local_intent(sources, plan))
    )


def test_missing_cause_and_story_goals_require_valid_references():
    sources = exchange()
    base = candidate(sources)
    intent = Intent(
        links=(Link(cause="ep-2:u1", effect="ep-2:u2"), Link(cause="ep-2:bad", effect="ep-2:u2")),
        required=("ep-2:u1",),
        redundant=("ep-1:u1",),
        ending="ep-2:u1",
    )
    issues = diagnose(base, sources, intent)
    assert CutIssue(segment=1, edge="setup", evidence="ep-2:u1", kind="missing_cause") in issues
    assert all(i.evidence != "ep-2:bad" for i in issues)
    assert {"redundant", "missing_ending"} <= {i.kind for i in issues}
    assert not diagnose(base, sources, Intent(links=(Link(cause="ep-2:u2", effect="ep-1:u1"),)))


def test_opening_and_ending_extensions_use_only_original_ids():
    sources = (
        episode(1, (2000, 2600, "Wait."), (3000, 3700, "Listen.")),
        episode(2, (6000, 7500, "You."), (9000, 9150, "Get out.")),
    )
    base = candidate(sources)
    first = replace(
        sources[0],
        observations=(Observation(start_ms=0, end_ms=1500, description="She opens the door."),),
    )
    last = replace(
        sources[1],
        observations=(Observation(start_ms=9300, end_ms=10100, description="He leaves."),),
    )
    intent = Intent(opening="ep-1:v1", ending="ep-2:v1", required=("ep-2:u1",))
    issues = diagnose(base, (first, last), intent)
    assert CutIssue(segment=0, edge="first", kind="missing_opening", evidence="ep-1:v1") in issues
    assert CutIssue(segment=1, edge="last", kind="missing_ending", evidence="ep-2:v1") in issues
    assert CutIssue(segment=1, edge="first", kind="missing_required", evidence="ep-2:u1") in issues


def test_split_checks_trusted_words_on_the_actual_map_never_subtitle_anchors():
    sources = exchange()
    base = candidate(sources)
    point = base.plan.render_map.segments[1].source_start_ms
    # The ASR describes a word crossing the compiled cut; no candidate metadata is consulted.
    changed = episode(2, (point - 220, point + 220, "Wait!"), (10300, 11000, "His house."))
    broken = diagnose(base, (sources[0], changed), Intent())
    assert CutIssue(segment=1, edge="first", kind="split_dialogue", evidence="ep-2:u1") in broken
    sub = DialogueEvidence(
        episode_id="ep-2",
        start_ms=point - 200,
        end_ms=point + 300,
        sources=("local_ocr",),
        alignment="supplemental",
        text="overlay",
    )
    ctx = CutContext(episode_id="ep-2", ms=point, dialogue=(sub,), origin="local_ocr")
    issues = diagnose(base, sources, Intent(), (ctx,))
    assert issues and all(not i.confirmed and i.evidence is None for i in issues)
    assert not diagnose(base, sources, Intent(), (ctx.model_copy(update={"episode_id": "ep-1"}),))


def test_short_jump_needs_boundary_context_and_respects_silence_or_a_scene_change():
    first = episode(1, (1000, 1800, "One."), (2100, 3000, "Two."))
    sources = (first, exchange()[1])
    raw = {
        "candidates": [
            {"segments": [{"first": ref, "last": ref} for ref in ("ep-1:u1", "ep-1:u2", "ep-2:u1")]}
        ]
    }
    plans, errors = compile_edits(
        raw, sources, "a" * 64, max_segments=8, max_candidates=3, evidence_anchored=True
    )
    assert not errors
    base = Candidate(plan=plans[0])
    left, right, _ = base.plan.render_map.segments
    x, y = left.source_end_ms, right.source_start_ms
    context = CutContext(episode_id="ep-1", ms=x)
    second = CutContext(episode_id="ep-1", ms=y)

    def jumps(*contexts):
        return [
            i
            for i in diagnose(base, sources, Intent(), contexts)
            if i.kind == "jump_cut" and i.confirmed
        ]

    assert not jumps()
    assert jumps(context, second)
    assert not jumps(context.model_copy(update={"shot_ms": (x,)}), second)
    quiet = MsInterval(start_ms=x, end_ms=y)
    assert not jumps(context, second.model_copy(update={"silence": (quiet,)}))


def test_clipped_action_uses_observation_and_local_boundary():
    sources = exchange()
    base = candidate(sources)
    x = base.plan.render_map.segments[1].source_start_ms
    observation = Observation(start_ms=x - 500, end_ms=x + 700, description="She turns away.")
    sources = sources[0], replace(sources[1], observations=(observation,))
    point = CutContext(episode_id="ep-2", ms=x)
    intent = Intent(highlights=("ep-2:v1",))
    assert any(
        i.kind == "cut_action" and i.confirmed for i in diagnose(base, sources, intent, (point,))
    )
    assert not any(
        i.kind == "cut_action" and i.confirmed
        for i in diagnose(
            base,
            sources,
            intent,
            (point.model_copy(update={"shot_ms": (x,)}),),
        )
    )
