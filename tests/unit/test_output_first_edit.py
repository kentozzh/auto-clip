import asyncio
from dataclasses import replace
from fractions import Fraction
from math import ceil
from pathlib import Path

import pytest

from auto_clip.media.timeline import rational
from auto_clip.models import (
    InputAsset,
    InputEpisode,
    MsInterval,
    TimelineMap,
    Transcript,
    Utterance,
    Word,
)


def source(index, *, end=240_000, step=1000):
    from auto_clip.editing.output_first import EditSource

    source_hash = str(index) * 64
    return EditSource(
        episode=InputEpisode(
            episode_id=f"ep-{index}",
            episode_index=index,
            asset=InputAsset(
                asset_id=source_hash,
                sha256=source_hash,
                path=Path(f"source-{index}.mp4"),
                original_name=f"source-{index}.mp4",
                size_bytes=1,
            ),
        ),
        timeline=TimelineMap.model_validate(
            {
                "common_origin": rational(0),
                "streams": [
                    {
                        "stream_index": 0,
                        "original_time_base": rational(1 / 1024),
                        "normalized_time_base": rational(1 / 1024),
                        "points": [
                            {
                                "original_pts": rational(n * 1024 // 1000),
                                "normalized_pts": rational(n * 1024 // 1000),
                            }
                            for n in range(0, end, step)
                        ],
                    }
                ],
            }
        ),
        video_end=rational(end // 1000),
        video_presentation=MsInterval(start_ms=0, end_ms=end),
    )


def segment(episode, start, end, **extra):
    return {"episode_id": f"ep-{episode}", "start_ms": start, "end_ms": end, **extra}


def candidates(*segments):
    return {"candidates": [{"segments": items} for items in segments]}


def test_single_episode_retry_identifies_used_and_other_selectable_episodes():
    from auto_clip.editing.output_first import compile_edits

    episodes = (spoken(source(1), (1000, 3000), (5000, 6000)),
                spoken(source(2), (1000, 3000)), source(3))
    plans, errors = compile_edits(
        candidates([{"first": "ep-1:u1", "last": "ep-1:u1"}] * 2),
        episodes, "a" * 64, max_segments=8, max_candidates=3, evidence_anchored=True,
    )
    assert not plans
    assert "ep-1" in errors[0] and "ep-2" in errors[0] and "ep-3" not in errors[0]


def fractional_edge_source():
    from auto_clip.editing.output_first import Observation

    # With a nonzero common origin the first and last boundaries are 114.6 and 1114.4 ms.
    timeline = TimelineMap.model_validate({
        "common_origin": rational(2),
        "streams": [{
            "stream_index": 0,
            "original_time_base": rational(Fraction(1, 10000)),
            "normalized_time_base": rational(Fraction(1, 10000)),
            "points": [{"original_pts": rational(tick), "normalized_pts": rational(tick - 20000)}
                       for tick in range(21146, 31144, 1000)],
        }],
    })
    return replace(
        source(1), timeline=timeline, video_end=rational(Fraction(31144, 10000)),
        video_presentation=MsInterval(start_ms=114, end_ms=1115),
        observations=(
            Observation(start_ms=114, end_ms=500, description="A valve opens."),
            Observation(start_ms=900, end_ms=1115, description="The alarm sounds."),
        ),
    )


def test_full_frame_edge_anchors_use_render_clock_without_extending_the_output():
    from auto_clip.editing.output_first import _planning_evidence, compile_edits

    first = fractional_edge_source()
    second = spoken(source(2), (1000, 3000))
    choices = ({"first": "ep-1:v1", "last": "ep-1:v2"}, {"first": "ep-2:u1", "last": "ep-2:u1"})
    plans, rejected = compile_edits(
        candidates(choices), (first, second), "a" * 64,
        max_segments=8, max_candidates=3, evidence_anchored=True,
    )
    assert not rejected
    part = plans[0].render_map.segments[0]
    assert (part.source_start_pts, part.source_end_pts) == (rational(21146), rational(31144))
    assert (part.source_start_ms, part.source_end_ms) == (115, 1114)
    length = part.output_end_ms - part.output_start_ms
    assert length == 999 and ceil(Fraction(length * 30, 1000)) == 30
    evidence = _planning_evidence(first)
    assert evidence["video_presentation"] == {"start_ms": 115, "end_ms": 1114}
    assert evidence["observations"][0]["start_ms"] == plans[0].story.opening.start_ms == 115
    assert evidence["observations"][1]["end_ms"] == plans[0].story.transitions[0].setup.end_ms == 1114
    with pytest.raises(ValueError, match="not fully included"):
        plans[0].story.coverage((part.model_copy(update={"source_end_ms": 1113}),
                                 plans[0].render_map.segments[1]))


@pytest.mark.parametrize(("start", "end"), [(113, 500), (900, 1116), (114, 115), (1114, 1115)])
def test_uncovered_or_unrepresentable_edge_evidence_is_not_offered_or_compiled(start, end):
    from auto_clip.editing.output_first import Observation, _planning_evidence, compile_edits

    first = fractional_edge_source()
    first = replace(first, observations=(
        Observation(start_ms=start, end_ms=end, description="Invalid edge."),
        *first.observations,
    ))
    second = spoken(source(2), (1000, 3000))
    bad, good = ({"first": key, "last": key} for key in ("ep-1:v1", "ep-1:v2"))
    ending = {"first": "ep-2:u1", "last": "ep-2:u1"}
    plans, rejected = compile_edits(
        candidates((bad, ending), (good, ending)), (first, second), "a" * 64,
        max_segments=8, max_candidates=3, evidence_anchored=True,
    )
    assert [plan.candidate_id for plan in plans] == ["candidate-2"]
    assert len(rejected) == 1 and "ep-1:v1" in rejected[0]
    notes = _planning_evidence(first)["observations"]
    assert [note["evidence_id"] for note in notes] == ["ep-1:v2", "ep-1:v3"]


def spoken(source_asset, *word_times):
    words = tuple(
        Word(
            word_id=f"w{index}", raw_text="word", display_text="word", confidence=0.9,
            utterance_id="u1", start_ms=start, end_ms=end,
        )
        for index, (start, end) in enumerate(word_times, 1)
    )
    return replace(source_asset, transcript=Transcript(
        words=words, trustworthy=True,
        utterances=(Utterance(
            utterance_id="u1", text="A complete line.", start_ms=words[0].start_ms,
            end_ms=words[-1].end_ms, word_ids=tuple(word.word_id for word in words),
        ),),
    ))


def test_cross_episode_cut_keeps_full_line_and_fits_duration_cap():
    from auto_clip.editing.output_first import compile_edits

    first = spoken(source(1, step=100), (108240, 108720), (109740, 110620))
    plans, rejected = compile_edits(
        candidates((segment(1, 0, 108600), segment(2, 0, 71400))),
        (first, source(2, step=100)), "a" * 64, max_segments=8, max_candidates=3,
    )
    assert not rejected
    outgoing, incoming = plans[0].render_map.segments
    assert outgoing.source_end_ms == 110699
    assert incoming.episode_id == "ep-2"
    assert 179900 <= plans[0].duration_ms <= 180000


def test_planning_exposes_protected_boundaries_and_explains_rejected_cuts():
    from auto_clip.editing.output_first import Observation, _planning_evidence, compile_edits

    # The anchor begins inside a speech run like the one observed at 89.12 s in episode 10.
    first = replace(spoken(source(1), (25780, 27520), (89120, 95560)), observations=(
        Observation(start_ms=89120, end_ms=90000, description="The character answers."),
    ))
    second = spoken(source(2), (0, 115000))
    evidence = _planning_evidence(first)
    assert evidence["cut_bounds"]["ep-1:v1"] == [25000, 96000, False]
    assert evidence["cut_bounds"]["ep-1:u1"] == [25000, 96000, True]
    end = {"first": "ep-2:u1", "last": "ep-2:u1"}
    def compile_pair(anchor):
        return compile_edits(candidates(({"first": anchor, "last": anchor}, end)), (first, second),
                             "a" * 64, max_segments=8, max_candidates=3, evidence_anchored=True)

    plans, rejected = compile_pair("ep-1:v1")
    assert not plans and all(token in rejected[0] for token in ("ep-1:v1", "89120", "25000", "12000"))
    plans, rejected = compile_pair("ep-1:u1")
    assert not plans and all(token in rejected[0] for token in ("186000", "6000", "ep-1", "96000"))
    assert "[25780, 95560) -> [25000, 96000)" in rejected[0]


@pytest.mark.parametrize("bad_head", [True, False])
def test_repair_choices_recompile_with_protected_dialogue_and_duration(bad_head):
    from auto_clip.editing.output_first import Observation, compile_edits
    from auto_clip.editing.output_first_repair import repair_options

    first = replace(spoken(source(1), (25780, 27520), (89120, 95560)), observations=(
        Observation(start_ms=89120, end_ms=90000, description="The character answers."),
    ))
    second = replace(source(2), observations=(
        Observation(start_ms=0, end_ms=15000, description="A letter arrives."),
        Observation(start_ms=100000, end_ms=115000, description="The letter is opened."),
    ))
    first_id = "ep-1:v1" if bad_head else "ep-1:u1"
    raw = candidates(({"first": first_id, "last": first_id},
                      {"first": "ep-2:v1", "last": "ep-2:v2"}))
    sources = (first, second)
    limits = {"max_candidates": 3, "max_segments": 8}
    def compile_response(response, options=()):
        return compile_edits(response, sources, "a" * 64, evidence_anchored=True,
                             repair_options=options, **limits)

    assert not compile_response(raw)[0]
    options = repair_options(raw["candidates"], sources, "a" * 64, **limits)
    assert options
    assert not compile_response(raw, options)[0]
    for option in options:
        plans, rejected = compile_response({"candidates": [{"repair_id": option["repair_id"]}]}, options)
        assert not rejected and plans[0].duration_ms == option["duration_ms"] <= 180000
        part = plans[0].render_map.segments[0]
        assert (part.source_start_ms, part.source_end_ms) == (25000, 96000)
        assert plans[0].story.opening.evidence_id == "ep-1:u1"


def test_replan_reorders_reversed_anchors_then_fits_and_reviews_the_edit():
    from auto_clip.editing.output_first import Observation, compile_edits
    from auto_clip.editing.output_first_repair import repair_options

    # Two 100-second scenes with mixed visual/dialogue anchors. The first has
    # reversed endpoints and explicitly names the middle beat as its setup.
    sources = tuple(replace(spoken(source(i), (99000, 100000)), observations=(
        Observation(start_ms=0, end_ms=1000, description="A decision is announced."),
        Observation(start_ms=60000, end_ms=61000, description="A witness explains why."),
    )) for i in (1, 2))
    raw = candidates((
        {"first": "ep-1:u1", "last": "ep-1:v1", "setup": "ep-1:v2"},
        {"first": "ep-2:v1", "last": "ep-2:u1"},
    ))
    limits = {"max_candidates": 3, "max_segments": 8}

    def compile_response(response, options=()):
        return compile_edits(response, sources, "a" * 64, evidence_anchored=True,
                             repair_options=options, **limits)

    error = compile_response(raw)[1][0]
    assert "precedes" in error and "ep-1:u1" in error and "99000 ms" in error and "at 0 ms" in error
    options = repair_options(raw["candidates"], sources, "a" * 64, **limits)
    option = next((o for o in options if o["segments"][0].get("setup") == "ep-1:v2"
                   and o["segments"][0]["first"] == "ep-1:v1"
                   and o["segments"][-1]["last"] == "ep-2:u1"
                   and 120000 <= o["duration_ms"] <= 180000), None)
    assert option is not None
    assert not compile_response(raw, options)[0]
    approved, errors = compile_response({"candidates": [{"repair_id": option["repair_id"]}]}, options)
    assert not errors and approved[0].duration_ms == option["duration_ms"]
    assert approved[0].story.transitions[0].setup.evidence_id == "ep-1:v2"


def test_overlong_repair_can_keep_an_interior_beat_and_the_original_payoff():
    from auto_clip.editing.output_first import Observation, compile_edits
    from auto_clip.editing.output_first_repair import repair_options

    # Both scenes together run 200 s. Collapsing either to one endpoint leaves only 101 s.
    sources = tuple(replace(source(i), observations=tuple(
        Observation(start_ms=ms, end_ms=ms + 1000, description="A verified action.")
        for ms in (0, 24000, 75000, 99000)
    )) for i in (1, 2))
    raw = candidates(tuple({"first": f"ep-{i}:v1", "last": f"ep-{i}:v4"} for i in (1, 2)))
    limits = {"max_candidates": 3, "max_segments": 8}
    options = repair_options(raw["candidates"], sources, "a" * 64, **limits)
    assert any(120000 <= o["duration_ms"] <= 180000 and o["segments"][0]["first"] == "ep-1:v1"
               and o["segments"][-1]["last"] == "ep-2:v4" for o in options)
    for option in options:
        plans, errors = compile_edits({"candidates": [{"repair_id": option["repair_id"]}]},
                                     sources, "a" * 64, repair_options=options,
                                     evidence_anchored=True, **limits)
        assert not errors and plans[0].duration_ms == option["duration_ms"]
        assert option["source_intervals_ms"] == tuple(
            (seg.episode_id, seg.source_start_ms, seg.source_end_ms)
            for seg in plans[0].render_map.segments
        )


def test_same_episode_cuts_do_not_split_a_line_in_an_interword_gap():
    from auto_clip.editing.output_first import compile_edits

    first = spoken(source(1, step=100), (30250, 30700), (31500, 32650))
    plans, rejected = compile_edits(
        candidates((segment(1, 0, 30900), segment(1, 31200, 45000), segment(2, 0, 90000))),
        (first, source(2)), "a" * 64, max_segments=8, max_candidates=3,
    )
    assert not rejected
    left, right, other = plans[0].render_map.segments
    assert left.source_end_ms == right.source_start_ms == 30199
    assert right.source_end_ms == 45000
    assert other.source_end_ms == 90000


def test_duration_fit_uses_quiet_margins_before_opening_a_new_gap():
    from auto_clip.editing.output_first import compile_edits

    first = spoken(source(1, step=100), (108900, 109300), (110200, 110500))
    second = spoken(source(2, step=100), (8000, 9000), (65000, 69800))
    plans, rejected = compile_edits(
        candidates((segment(1, 0, 60000), segment(1, 60000, 109200), segment(2, 0, 70800))),
        (first, second), "a" * 64, max_segments=8, max_candidates=3,
    )
    assert not rejected
    first_cut, outgoing, _ = plans[0].render_map.segments
    assert first_cut.source_end_ms == outgoing.source_start_ms == 60000
    assert outgoing.source_end_ms == 110500
    assert plans[0].duration_ms <= 180000


def test_recovery_shortening_stops_before_the_whole_line():
    from auto_clip.editing.output_first import compile_edits, shorten_plan

    first = spoken(source(1, step=100), (50250, 50950), (51800, 52550))
    sources = (first, source(2, end=1000, step=1000))
    plans, rejected = compile_edits(
        candidates((segment(1, 50000, 53000), segment(2, 0, 1000))), sources,
        "a" * 64, max_segments=8, max_candidates=3,
    )
    assert not rejected
    shortened = shorten_plan(plans[0], sources, 2500)
    assert shortened.render_map.segments[0].source_end_ms == 50199
    assert shortened.render_map.segments[1].source_end_ms == 1000


@pytest.mark.parametrize(("line_start", "expected_ms"), [(172560, 124500), (176000, 112300)])
def test_short_plan_only_adds_nearby_complete_dialogue(line_start, expected_ms):
    from auto_clip.editing.output_first import compile_edits, extend_short_plan

    sources = (
        source(1),
        spoken(source(2, step=100), (line_start, line_start + 500), (181500, 181960)),
    )
    plans, rejected = compile_edits(
        candidates((segment(1, 0, 95000), segment(2, 152500, 169800))),
        sources, "a" * 64, max_segments=8, max_candidates=3,
    )
    assert not rejected
    expanded = extend_short_plan(plans[0], sources)
    assert expanded.duration_ms == expected_ms
    former, latter = expanded.render_map.segments
    assert former == plans[0].render_map.segments[0]
    assert latter.source_start_ms == 152500
    if expected_ms >= 120000:
        assert latter.source_end_ms == 182000


@pytest.mark.parametrize(
    ("defect", "reason"),
    [
        ("missing_story", "story contract is required"),
        ("missing_jump", "missing continuity evidence for segment 2"),
        ("omitted_setup", "not fully included"),
        ("wrong_episode", "unknown evidence ID"),
        ("reversed", "setup must precede the entry"),
    ],
)
def test_story_contract_rejects_unverifiable_transitions(defect, reason):
    from auto_clip.editing.output_first import Observation, compile_edits

    first = replace(spoken(source(1), (4000, 6000), (8000, 10000)), observations=(
        Observation(start_ms=70000, end_ms=75000, description="A relevant flashback."),
    ))
    second = spoken(source(2), (2000, 4000), (6000, 8000))
    story = {
        "opening": "ep-1:u1", "payoff": "ep-2:u1",
        "transitions": [{"setup": "ep-1:u1", "entry": "ep-2:u1"}],
    }
    valid = {"segments": [segment(1, 0, 64000), segment(2, 0, 60000)], "story": story}
    bad = {"segments": list(valid["segments"]), "story": dict(story)}
    if defect == "missing_story":
        del bad["story"]
    elif defect == "missing_jump":
        bad["story"]["transitions"] = []
    elif defect == "omitted_setup":
        bad["story"]["transitions"] = [{
            "setup": "ep-1:v1",
            "entry": "ep-2:u1",
        }]
    elif defect == "wrong_episode":
        bad["story"]["transitions"] = [{"setup": "ep-3:u1", "entry": "ep-2:u1"}]
    else:
        bad["story"]["transitions"] = [{"setup": "ep-2:u1", "entry": "ep-1:u1"}]
    plans, rejected = compile_edits(
        {"candidates": [bad, valid]}, (first, second), "a" * 64,
        max_segments=8, max_candidates=3, require_story=True,
    )
    assert len(plans) == 1
    assert plans[0].candidate_id == "candidate-2"
    assert reason in rejected[0]


def test_visual_story_evidence_survives_duration_trimming():
    from auto_clip.editing.output_first import Observation, compile_edits, shorten_plan

    first = replace(source(1), observations=(
        Observation(start_ms=0, end_ms=10000, description="A mechanic starts a trial run."),
        Observation(start_ms=140000, end_ms=150000, description="The valve sticks open."),
    ))
    second = replace(source(2), observations=(
        Observation(start_ms=0, end_ms=10000, description="Fluid leaks from the same valve."),
    ))
    opening, setup, payoff = "ep-1:v1", "ep-1:v2", "ep-2:v1"
    story = {"opening": opening, "payoff": payoff, "transitions": [
        {"setup": setup, "entry": payoff},
    ]}
    sections = [segment(1, 0, 150000, removable=True), segment(2, 0, 50000)]
    corrupted = story | {"transitions": [
        {"setup": {"observation_id": setup, "start_ms": 139000, "end_ms": 145000}, "entry": payoff},
    ]}
    plans, rejected = compile_edits(
        {"candidates": [
            {"segments": sections, "story": corrupted}, {"segments": sections, "story": story},
        ]},
        (first, second), "a" * 64, max_segments=8, max_candidates=3, require_story=True,
    )
    assert len(plans) == 1
    assert "story.transitions.0.setup: Input should be a valid string" in rejected[0]
    selected = shorten_plan(plans[0], (first, second), 175000)
    assert selected.duration_ms == 175000
    assert selected.render_map.segments[0].source_end_ms >= 150000
    assert selected.render_map.segments[1].source_end_ms >= 10000


def test_story_checks_a_large_same_episode_gap_as_well_as_episode_changes():
    from auto_clip.editing.output_first import Observation, compile_edits

    first = replace(spoken(source(1), (2000, 8000)), observations=(
        Observation(start_ms=60000, end_ms=72000, description="A detective finds a second key."),
    ))
    second = spoken(source(2), (3000, 7500))
    clue = "ep-1:v1"
    opening, payoff = "ep-1:u1", "ep-2:u1"
    links = [{"setup": opening, "entry": clue}, {"setup": clue, "entry": payoff}]
    sections = [segment(1, 0, 50000), segment(1, 60000, 100000), segment(2, 0, 50000)]
    story = {"opening": opening, "payoff": payoff, "transitions": links}
    plans, rejected = compile_edits(
        {"candidates": [
            {"segments": sections, "story": story | {"transitions": links[1:]}},
            {"segments": sections, "story": story},
        ]},
        (first, second), "a" * 64, max_segments=8, max_candidates=3, require_story=True,
    )
    assert "missing continuity evidence for segment 2" in rejected[0]
    assert len(plans) == 1
    assert plans[0].duration_ms == 140000


def test_planning_uses_compact_dialogue_and_keeps_long_visual_context():
    from auto_clip.editing.output_first import Observation, request_edits

    word = Word(
        word_id="w1", raw_text="surgery", display_text="surgery", confidence=0.9,
        utterance_id="u1", start_ms=29400, end_ms=32740,
    )
    transcript = Transcript(
        words=(word,), trustworthy=True,
        utterances=(Utterance(
            utterance_id="u1", start_ms=29400, end_ms=32740,
            text="Grandpa can finally have the surgery.", word_ids=("w1",),
        ),),
    )
    detail = Observation(
        start_ms=74000, end_ms=86000, description="The man steps out from behind the curtain.",
    )
    context = Observation(
        start_ms=75000, end_ms=120000, description="The doctor discusses what happened.",
    )
    episode = replace(source(1), transcript=transcript, observations=(detail, context))

    class Planner:
        async def generate(self, request, profile, call_context):
            return request

    request = asyncio.run(request_edits(
        (episode,), None, Planner(), None, max_segments=8, max_candidates=3,
        preferred_duration_ms=(135000, 165000),
    ))
    evidence = request.payload["episodes"][0]
    assert evidence["observations"] == [detail.model_dump() | {"evidence_id": "ep-1:v1"}]
    assert evidence["scene_context"] == [context.model_dump()]
    assert evidence["dialogue"] == [["ep-1:u1", 29400, 32740, "Grandpa can finally have the surgery."]]
    schema = request.output_schema
    assert request.defer_item_validation == "candidates"
    assert schema["$defs"]["_BeatSegment"]["required"] == ["first", "last"]
    assert schema["$defs"]["_BeatSegment"]["properties"]["first"]["type"] == "string"


def test_visual_ids_use_verified_intervals_and_recover_nearby_safe_cut_edges():
    from auto_clip.editing.output_first import Observation, compile_edits

    first = replace(spoken(source(1, step=100), (59500, 60500)), observations=(
        Observation(start_ms=4500, end_ms=6000, description="A mechanic spots the leak."),
        Observation(start_ms=58000, end_ms=60000, description="The mechanic turns the valve."),
        Observation(start_ms=58000, end_ms=64000, description="He leaves the lab."),
    ))
    second = replace(source(2, step=100), observations=(
        Observation(start_ms=1000, end_ms=4000, description="A gauge registers the change."),
        Observation(start_ms=61000, end_ms=65000, description="The alarm goes quiet."),
    ))
    story = {"opening": "ep-1:v1", "payoff": "ep-2:v2", "transitions": [
        {"setup": "ep-1:v2", "entry": "ep-2:v1"},
    ]}
    selected = [segment(1, 5000, 59500), segment(2, 0, 64500)]
    distant = story | {"transitions": [{"setup": "ep-1:v3", "entry": "ep-2:v1"}]}
    unknown = story | {"opening": "ep-1:v999"}
    plans, rejected = compile_edits(
        {"candidates": [{"segments": selected, "story": item}
                        for item in (distant, unknown, story)]},
        (first, second), "a" * 64, max_segments=8, max_candidates=3, require_story=True,
    )
    assert len(plans) == 1
    assert "ep-1:v3" in rejected[0] and "not fully included" in rejected[0]
    assert "ep-1:v999" in rejected[1] and "unknown" in rejected[1]
    plan = plans[0]
    left, right = plan.render_map.segments
    assert left.source_start_ms <= 4500 and left.source_end_ms >= 60500
    assert right.source_end_ms == 65000
    assert (plan.story.payoff.start_ms, plan.story.payoff.end_ms) == (61000, 65000)


def test_evidence_anchored_edit_compiles_complete_dialogue_and_merges_overlaps():
    from auto_clip.editing.output_first import Observation, compile_edits

    first = replace(spoken(source(1, step=100), (59200, 62400)), observations=(
        Observation(start_ms=500, end_ms=4500, description="A mechanic spots the leak."),
        Observation(start_ms=59000, end_ms=61000, description="The pressure changes."),
        Observation(start_ms=64000, end_ms=67000, description="He closes the valve."),
    ))
    second = replace(source(2, step=100), observations=(
        Observation(start_ms=1400, end_ms=3200, description="The gauge registers the change."),
        Observation(start_ms=61000, end_ms=65000, description="The alarm goes quiet."),
        Observation(start_ms=0, end_ms=200000, description="A long scene summary."),
    ))
    opening = {"first": "ep-1:v1", "last": "ep-1:v2"}
    overlapping = {"first": "ep-1:u1", "last": "ep-1:v3", "setup": "ep-1:v2"}
    ending = {"first": "ep-2:v1", "last": "ep-2:v2"}
    broad = ending | {"last": "ep-2:v3"}
    plans, rejected = compile_edits(
        {"candidates": [{"segments": [opening, overlapping, end]}
                        for end in (broad, ending)]},
        (first, second), "a" * 64, max_segments=8, max_candidates=3, evidence_anchored=True,
    )
    assert len(plans) == 1
    assert "ep-2:v3" in rejected[0]
    left, right = plans[0].render_map.segments
    assert (left.source_start_ms, left.source_end_ms) == (500, 67000)
    assert 1390 <= right.source_start_ms <= 1400
    assert right.source_end_ms == 65000
    assert plans[0].story.transitions[0].setup.evidence_id == "ep-1:v2"
    assert plans[0].story.transitions[0].entry.evidence_id == "ep-2:v1"


def test_dialogue_references_replace_guessed_times_before_frame_alignment():
    from auto_clip.editing.output_first import compile_edits

    word = Word(
        word_id="w1", raw_text="behind", display_text="behind", confidence=0.9,
        utterance_id="u1", start_ms=75_320, end_ms=76_240,
    )
    first = replace(source(1, step=100), transcript=Transcript(
        words=(word,), trustworthy=True,
        utterances=(Utterance(
            utterance_id="u1", start_ms=75_320, end_ms=76_240,
            text="Who's back there?", word_ids=("w1",),
        ),),
    ))
    valid = (
        segment(1, 48000, 54000, start_utterance_id="ep-1:u1", end_utterance_id="ep-1:u1"),
        segment(2, 0, 5000),
    )
    cross_episode = (segment(1, 48000, 54000),
                     segment(2, 0, 5000, start_utterance_id="ep-1:u1"))
    plans, rejected = compile_edits(
        candidates(cross_episode, valid),
        (first, replace(source(2), transcript=first.transcript)), "a" * 64,
        max_segments=8, max_candidates=3,
    )
    assert len(plans) == 1
    assert "unknown start_utterance_id" in rejected[0]
    selected = plans[0].render_map.segments[0]
    assert selected.source_start_ms == 75_300
    assert selected.source_end_ms == 76_300


@pytest.mark.parametrize(("second_length", "expected"), [(118_000, 118_000), (140_000, 140_000)])
def test_short_candidates_keep_longest_but_target_band_has_priority(second_length, expected):
    from auto_clip.editing.output_first import compile_edits

    plans, rejected = compile_edits(
        candidates(
            (segment(1, 0, 60_000), segment(3, 0, 35_000)),
            (segment(1, 0, 60_000), segment(3, 0, second_length - 60_000)),
        ),
        (source(1), source(3)),
        "a" * 64,
        max_segments=8,
        max_candidates=3,
    )
    assert not rejected
    assert plans[0].render_map.segments[-1].output_end_ms == expected
    assert tuple(item.episode_index for item in plans[0].render_map.segments) == (1, 3)


def test_compression_drops_expendable_footage_then_trims_to_at_most_three_minutes():
    from auto_clip.editing.output_first import compile_edits

    plans, rejected = compile_edits(
        candidates(
            (segment(1, 0, 120_000), segment(2, 0, 40_000, removable=True), segment(3, 0, 90_000))
        ),
        (source(1), source(2), source(3)),
        "a" * 64,
        max_segments=8,
        max_candidates=3,
    )
    assert not rejected
    mapped = plans[0].render_map.segments
    assert [item.episode_index for item in mapped] == [1, 3]
    assert mapped[-1].output_end_ms == 180_000


def test_bad_candidate_cannot_block_other_candidates_or_create_a_new_source():
    from auto_clip.editing.output_first import compile_edits

    plans, rejected = compile_edits(
        candidates(
            (segment(1, 0, 70_000), segment(2, 0, 245_000)),
            (segment(1, 0, 80_000), segment(5, 0, 60_000)),
            (segment(1, 0, 70_000), segment(2, 0, 60_000)),
        ),
        (source(1), source(2)),
        "a" * 64,
        max_segments=8,
        max_candidates=3,
    )
    assert plans[0].render_map.segments[-1].output_end_ms == 130_000
    assert "ep-2" in rejected[0] and "245000" in rejected[0]
    assert "ep-5" in rejected[1]


def test_empty_planner_result_reports_why_no_edit_can_be_rendered():
    from auto_clip.editing.output_first import compile_edits

    plans, rejected = compile_edits(
        {"candidates": []}, (source(1), source(2)), "a" * 64,
        max_segments=8, max_candidates=3, evidence_anchored=True,
    )
    assert not plans
    assert rejected == ("Edit planner returned no candidates",)


def test_small_duration_overrun_does_not_drop_a_long_optional_segment():
    from auto_clip.editing.output_first import compile_edits

    plans, rejected = compile_edits(
        candidates(
            (segment(1, 0, 55_000), segment(2, 0, 90_000, removable=True), segment(3, 0, 40_000))
        ),
        (source(1), source(2), source(3)),
        "a" * 64,
        max_segments=8,
        max_candidates=3,
    )
    assert not rejected
    assert plans[0].duration_ms == 180_000
    assert tuple(item.episode_index for item in plans[0].render_map.segments) == (1, 2, 3)


def test_segment_that_cannot_fill_an_output_frame_does_not_count_as_an_episode():
    from auto_clip.editing.output_first import compile_edits

    plans, rejected = compile_edits(
        candidates((segment(1, 0, 8), segment(2, 0, 1000))),
        (source(1, end=1000, step=8), source(2, end=1000)),
        "a" * 64,
        max_segments=8,
        max_candidates=3,
    )
    assert not plans
    assert "output frame" in rejected[0]
