"""Long-form EDL planning remains bound to a coherent, grounded cross-episode arc."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from auto_clip.config import ModelProfile
from auto_clip.models import (
    BundleClipPolicy,
    BundleEvidence,
    BundleRepairInstruction,
    EpisodeEvidence,
    EpisodeEvidenceItem,
    InputAsset,
    InputBundle,
    InputEpisode,
    StoryGraph,
)
from auto_clip.providers.base import CallContext, CallResult


class Recorder:
    async def record(self, event):
        pass


class Backend:
    def __init__(self, result):
        self.result = result
        self.requests = []

    async def generate(self, request, profile, context):
        self.requests.append(request)
        return CallResult(data=self.result, configured_model=profile.model)


def _anchor(index, event):
    return {
        "episode_id": f"ep-{index}",
        "source_hash": ("a" if index == 2 else "b") * 64,
        "event_id": event,
    }


def _episode(index, digest):
    source = EpisodeEvidence.model_validate(
        {
            "source_hash": digest,
            "source_duration_ms": 90_000,
            "timeline": {
                "common_origin": {"numerator": 0, "denominator": 1},
                "streams": [
                    {
                        "stream_index": 0,
                        "original_time_base": {"numerator": 1, "denominator": 1000},
                        "normalized_time_base": {"numerator": 1, "denominator": 1000},
                        "points": [
                            {
                                "original_pts": {"numerator": 0, "denominator": 1},
                                "normalized_pts": {"numerator": 0, "denominator": 1},
                            }
                        ],
                    }
                ],
            },
            "transcript": {"empty_reason": "no_audio"},
            "boundaries": {
                "shots": [
                    {
                        "shot_id": "shot-1",
                        "start_ms": 0,
                        "end_ms": 90_000,
                        "pts": {
                            "start_pts": {"numerator": 0, "denominator": 1},
                            "end_pts": {"numerator": 90, "denominator": 1},
                        },
                    }
                ]
            },
            "events": {
                "source_hash": digest,
                "subtitle_presence": "absent",
                "events": [
                    {
                        "event_id": f"event-{n}",
                        "start_ms": (n - 1) * 30_000,
                        "end_ms": n * 30_000,
                        "facts": [f"Change {n}"],
                        "change": f"The conflict advances {n}",
                        "unresolved_question": "Will she escape?"
                        if index == 3 and n == 3
                        else None,
                        "prerequisite_event_ids": [f"event-{n - 1}"] if n > 1 else [],
                        "evidence": [
                            {
                                "evidence_id": f"event-{n}",
                                "kind": "event",
                                "start_ms": (n - 1) * 30_000,
                                "end_ms": n * 30_000,
                            }
                        ],
                    }
                    for n in (1, 2, 3)
                ],
            },
        }
    )
    item = InputEpisode(
        episode_id=f"ep-{index}",
        episode_index=index,
        asset=InputAsset(
            asset_id=f"asset-{index}",
            sha256=digest,
            path=Path(f"ep-{index}.mov"),
            original_name=f"ep-{index}.mov",
            size_bytes=100,
        ),
    )
    return EpisodeEvidenceItem(episode=item, evidence=source)


def inputs():
    items = (_episode(2, "a" * 64), _episode(3, "b" * 64))
    evidence = BundleEvidence(
        bundle=InputBundle(episodes=tuple(i.episode for i in items)), items=items
    )
    refs = tuple(_anchor(index, f"event-{n}") for index in (2, 3) for n in (1, 2, 3))
    graph = StoryGraph.model_validate(
        {
            "bundle_hash": evidence.bundle.bundle_hash,
            "event_links": [
                {
                    "kind": "prerequisite",
                    "from_event": refs[3],
                    "to_event": refs[1],
                    "evidence": [
                        {
                            "episode_id": "ep-2",
                            "source_hash": "a" * 64,
                            "evidence_id": "event-2",
                            "kind": "event",
                            "start_ms": 30_000,
                            "end_ms": 60_000,
                        },
                        {
                            "episode_id": "ep-3",
                            "source_hash": "b" * 64,
                            "evidence_id": "event-1",
                            "kind": "event",
                            "start_ms": 0,
                            "end_ms": 30_000,
                        },
                    ],
                }
            ],
            "arcs": [
                {
                    "arc_id": "arc-1",
                    "event_refs": refs,
                    "opening_event": refs[0],
                    "highlight_event": refs[4],
                    "ending_event": refs[-1],
                    "unresolved_question": "Will she escape?",
                }
            ],
        }
    )
    return evidence, graph


def candidate(evidence, segments=None, *, version=1):
    segments = segments or [
        (2, 0, 60_000, ["event-1", "event-2", "shot-1"]),
        (3, 0, 90_000, ["event-1", "event-2", "event-3", "shot-1"]),
    ]
    places = [
        (2, "event-1", 0, 30_000),
        (2, "event-2", 30_000, 60_000),
        (3, "event-1", 0, 30_000),
        (3, "event-2", 30_000, 60_000),
        (3, "event-3", 60_000, 90_000),
        (3, "event-1", 0, 30_000),
    ]
    dims = (
        "opening_hook",
        "comprehensibility",
        "conflict_progression",
        "highlight",
        "ending_suspense",
        "continuity",
    )
    return {
        "candidate_id": "c1",
        "bundle_hash": evidence.bundle.bundle_hash,
        "arc_id": "arc-1",
        "version": version,
        "segments": [
            {
                "episode_id": f"ep-{idx}",
                "source_hash": ("a" if idx == 2 else "b") * 64,
                "start_ms": start,
                "end_ms": end,
                "evidence_ids": ids,
            }
            for idx, start, end, ids in segments
        ],
        "quality": {
            "scores": {name: 2 for name in dims},
            "evidence": [
                {
                    "dimension": name,
                    "explanation": "Source-visible event",
                    "locations": [
                        {
                            "episode_id": f"ep-{idx}",
                            "source_hash": ("a" if idx == 2 else "b") * 64,
                            "kind": "event",
                            "evidence_id": event,
                            "start_ms": start,
                            "end_ms": end,
                        }
                    ],
                }
                for name, (idx, event, start, end) in zip(dims, places, strict=True)
            ],
        },
        "ranking_reason": "Complete causal arc",
        "risks": [],
    }


def run(response, evidence, graph, repair=None):
    from auto_clip.editing.planning import propose_bundle_candidates

    backend = Backend(response)
    profile = ModelProfile(provider="vision", model="gemini-3.8-flash", options={})
    context = CallContext(
        "job", "plan", datetime.now(UTC) + timedelta(seconds=30), "edit_planning", Recorder()
    )
    batch = asyncio.run(
        propose_bundle_candidates(
            evidence, graph, BundleClipPolicy(), backend, profile, context, repair=repair
        )
    )
    return batch, backend


def test_grounded_two_episode_plan_is_accepted_in_one_request():
    evidence, graph = inputs()
    batch, backend = run(
        {"schema_version": "2", "candidates": [candidate(evidence)], "empty_reason": None},
        evidence,
        graph,
    )
    assert len(batch.candidates) == 1 and not batch.rejected
    assert batch.candidates[0].arc_id == "arc-1"
    assert len(batch.candidates[0].segments) == 2
    assert len(backend.requests) == 1
    assert backend.requests[0].payload["bundle_hash"] == evidence.bundle.bundle_hash
    assert backend.requests[0].payload["schema_version"] == "2"
    for episode in backend.requests[0].payload["episodes"]:
        assert "timeline" not in episode["evidence"]
        assert episode["evidence"]["boundaries"]["shots"][0]["shot_id"] == "shot-1"


@pytest.mark.parametrize("opening_ref", ["ref-1", "ref-999"])
def test_fixed_window_grading_cannot_invent_times_or_reference_another_event(opening_ref):
    source, graph = inputs()
    data = source.model_dump()
    data["items"][0]["evidence"]["events"]["events"][1]["prerequisite_event_ids"] = ()
    for item in data["items"]:
        episode = item["evidence"]
        episode["boundaries"]["shots"][0]["pts"]["end_pts"]["numerator"] = 90000
        episode["timeline"]["streams"][0]["points"] = [
            {"original_pts": {"numerator": t, "denominator": 1},
             "normalized_pts": {"numerator": t, "denominator": 1}}
            for t in (0, 30000, 60000)
        ]
    evidence = BundleEvidence.model_validate(data)
    arc = graph.arcs[0]
    graph = graph.model_copy(update={"arcs": (arc.model_copy(update={
        "event_refs": arc.event_refs[1:], "opening_event": arc.event_refs[1],
    }),)})
    refs = dict(zip(BundleClipPolicy().minimum_scores.model_dump(),
                    (opening_ref, "ref-2", "ref-3", "ref-4", "ref-5", "ref-3"), strict=True))
    result = {"schema_version": "2", "empty_reason": None, "candidates": [{
        "window_id": "window-1", "scores": dict.fromkeys(refs, 2),
        "ranking_reason": "A retained setup leads to an unresolved ending",
        "evidence": [{"dimension": dim, "explanation": "Retained event", "event_refs": [ref]}
                     for dim, ref in refs.items()],
    }]}
    batch, backend = run(result, evidence, graph)
    assert [w["duration_ms"] for w in backend.requests[0].payload["windows"]] == [150000]
    if opening_ref == "ref-999":
        assert not batch.candidates
        assert "unknown window or source event" in batch.rejected[0].reasons[0].message
    else:
        planned = batch.candidates[0]
        assert [(part.start_ms, part.end_ms) for part in planned.segments] == [
            (30000, 90000), (0, 90000),
        ]
        assert planned.quality.evidence[0].locations[0].evidence_id == "event-2"


def test_candidate_may_cite_a_measured_prerequisite_of_its_chosen_arc():
    evidence, graph = inputs()
    arc = graph.arcs[0]
    graph = graph.model_copy(update={"arcs": (arc.model_copy(update={
        "event_refs": arc.event_refs[1:], "opening_event": arc.event_refs[1],
    }),)})
    batch, _ = run({"schema_version": "2", "candidates": [candidate(evidence)],
                    "empty_reason": None}, evidence, graph)
    assert batch.candidates and not batch.rejected


@pytest.mark.parametrize("contains_speech", [False, True])
def test_only_a_silent_non_anchor_transition_may_be_skipped(contains_speech):
    source, graph = inputs()
    data = source.model_dump()
    second = data["items"][1]["evidence"]
    second["events"]["events"][1]["event_types"] = ("scene_transition", "aftermath")
    if contains_speech:
        second["boundaries"]["speech_regions"] = (
            {"region_id": "speech", "start_ms": 35000, "end_ms": 36000},
        )
    evidence = BundleEvidence.model_validate(data)
    arc = graph.arcs[0]
    options = arc.event_refs
    graph = graph.model_copy(update={"arcs": (arc.model_copy(update={
        "event_refs": (options[0], options[1], options[3], options[5]),
        "highlight_event": options[1],
    }),)})
    plan = candidate(evidence, segments=[
        (2, 0, 60000, ["event-1", "event-2"]),
        (3, 0, 30000, ["event-1"]),
        (3, 60000, 90000, ["event-3"]),
    ])
    quality = plan["quality"]["evidence"]
    quality[3]["locations"] = quality[1]["locations"]
    batch, _ = run({"schema_version": "2", "candidates": [plan], "empty_reason": None},
                   evidence, graph)
    if contains_speech:
        assert not batch.candidates
        assert any("Missing same-episode prerequisite" in reason.message
                   for reason in batch.rejected[0].reasons)
    else:
        assert batch.candidates and not batch.rejected


@pytest.mark.parametrize(("start_ms", "end_ms", "allowed"), [
    (0, 30200, True), (0, 32000, False), (31000, 32000, False), (29999, 30100, False),
])
def test_plan_quality_location_can_only_be_shrunk_to_real_retained_evidence(start_ms, end_ms, allowed):
    evidence, graph = inputs()
    proposal = candidate(evidence)
    location = proposal["quality"]["evidence"][2]["locations"][0]
    location.update(start_ms=start_ms, end_ms=end_ms)
    batch, _ = run({"schema_version": "2", "candidates": [proposal], "empty_reason": None},
                   evidence, graph)
    if allowed:
        assert batch.candidates[0].quality.evidence[2].locations[0].end_ms == 30000
    else:
        assert not batch.candidates
        assert "invalid evidence" in batch.rejected[0].reasons[0].message


@pytest.mark.parametrize("defect", ["short", "missing_bridge", "reverse", "wrong_anchor"])
def test_unfit_multi_episode_candidate_is_rejected_with_reason(defect):
    evidence, graph = inputs()
    proposal = candidate(evidence)
    if defect == "short":
        proposal["segments"][0]["end_ms"] = 30_000
        proposal["segments"][0]["evidence_ids"] = ["event-1", "shot-1"]
        proposal["segments"][1]["end_ms"] = 60_000
        proposal["segments"][1]["evidence_ids"] = ["event-1", "event-2", "shot-1"]
    elif defect == "missing_bridge":
        proposal["segments"][0]["end_ms"] = 30_000
        proposal["segments"][0]["evidence_ids"] = ["event-1", "shot-1"]
    elif defect == "reverse":
        proposal["segments"].reverse()
    else:
        proposal["segments"][1]["evidence_ids"][-1] = "fake-shot"
    batch, _ = run(
        {"schema_version": "2", "candidates": [proposal], "empty_reason": None}, evidence, graph
    )
    assert not batch.candidates
    assert batch.rejected[0].candidate_id == "c1"
    assert batch.rejected[0].reasons


def test_targeted_repair_cannot_change_uneditable_first_episode():
    evidence, graph = inputs()
    first, _ = run(
        {"schema_version": "2", "candidates": [candidate(evidence)], "empty_reason": None},
        evidence,
        graph,
    )
    base = first.candidates[0]
    repair = BundleRepairInstruction(
        candidate_id="c1",
        bundle_hash=evidence.bundle.bundle_hash,
        defects=({"code": "candidate_invalid", "stage": "review", "message": "ending"},),
        allowed_source_ranges=(base.segments[1],),
        version=2,
        base_candidate=base,
        editable_segment_indices=(1,),
    )
    changed = candidate(evidence, version=2)
    changed["segments"][0]["end_ms"] = 59_000
    batch, _ = run(
        {"schema_version": "2", "candidates": [changed], "empty_reason": None},
        evidence,
        graph,
        repair,
    )
    assert not batch.candidates
    assert any("non-editable" in reason.message for reason in batch.rejected[0].reasons)


def test_empty_plan_is_explicit_and_needs_no_candidate():
    evidence, graph = inputs()
    batch, backend = run(
        {"schema_version": "2", "candidates": [], "empty_reason": "No coherent two-episode cut"},
        evidence,
        graph,
    )
    assert not batch.candidates and not batch.rejected
    assert batch.empty_reason == "No coherent two-episode cut"
    assert len(backend.requests) == 1


def test_cross_episode_quality_evidence_cannot_be_relabelled():
    evidence, graph = inputs()
    proposal = candidate(evidence)
    proposal["quality"]["evidence"][0]["locations"][0]["episode_id"] = "ep-3"
    batch, _ = run(
        {"schema_version": "2", "candidates": [proposal], "empty_reason": None}, evidence, graph
    )
    assert not batch.candidates
    assert any("opening_hook" in problem.message for problem in batch.rejected[0].reasons)


def test_a_segment_with_only_a_shot_is_filler():
    evidence, graph = inputs()
    proposal = candidate(
        evidence,
        segments=[
            (2, 0, 60_000, ["event-1", "event-2", "shot-1"]),
            (3, 0, 60_000, ["event-1", "event-2", "shot-1"]),
            (3, 60_000, 90_000, ["shot-1"]),
        ],
    )
    batch, _ = run(
        {"schema_version": "2", "candidates": [proposal], "empty_reason": None}, evidence, graph
    )
    assert not batch.candidates
    assert any("event" in problem.message for problem in batch.rejected[0].reasons)


def test_repair_of_editable_segment_can_preserve_full_arc():
    evidence, graph = inputs()
    first, _ = run(
        {"schema_version": "2", "candidates": [candidate(evidence)], "empty_reason": None},
        evidence,
        graph,
    )
    base = first.candidates[0]
    repair = BundleRepairInstruction(
        candidate_id="c1",
        bundle_hash=evidence.bundle.bundle_hash,
        defects=({"code": "candidate_invalid", "stage": "review", "message": "ending"},),
        allowed_source_ranges=(base.segments[1],),
        version=2,
        base_candidate=base,
        editable_segment_indices=(1,),
    )
    changed = candidate(evidence, version=2)
    changed["segments"][1]["evidence_ids"] = ["event-1", "event-2", "event-3"]
    batch, _ = run(
        {"schema_version": "2", "candidates": [changed], "empty_reason": None},
        evidence,
        graph,
        repair,
    )
    assert len(batch.candidates) == 1
    assert batch.candidates[0].segments[0] == base.segments[0]


def test_cross_episode_jump_needs_supported_story_link():
    evidence, graph = inputs()
    graph = graph.model_copy(update={"event_links": ()})
    batch, _ = run(
        {"schema_version": "2", "candidates": [candidate(evidence)], "empty_reason": None},
        evidence,
        graph,
    )
    assert not batch.candidates
    assert any("cross-episode" in issue.message.lower() for issue in batch.rejected[0].reasons)


def test_retained_conflicted_dialogue_event_cannot_pass():
    evidence, graph = inputs()
    data = evidence.model_dump(mode="json")
    data["items"][0]["evidence"]["events"]["events"][0]["dialogue_grounding"] = "conflicted"
    conflicted = BundleEvidence.model_validate(data)
    batch, _ = run(
        {"schema_version": "2", "candidates": [candidate(conflicted)], "empty_reason": None},
        conflicted,
        graph,
    )
    assert not batch.candidates
    assert any("dialogue" in issue.message for issue in batch.rejected[0].reasons)


def test_planner_rejects_a_story_graph_with_opening_as_highlight():
    evidence, graph = inputs()
    bad_arc = graph.arcs[0].model_copy(update={"highlight_event": graph.arcs[0].opening_event})
    graph = graph.model_copy(update={"arcs": (bad_arc,)})
    batch, _ = run(
        {"schema_version": "2", "candidates": [candidate(evidence)], "empty_reason": None},
        evidence,
        graph,
    )
    assert not batch.candidates
    assert any("highlight" in issue.message.lower() for issue in batch.rejected[0].reasons)
