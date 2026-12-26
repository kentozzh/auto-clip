"""Cross-episode links must be source-anchored and time-direction aware."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from auto_clip.config import ModelProfile
from auto_clip.models import (
    BundleEvidence,
    CharacterUnknown,
    EpisodeEvidenceItem,
    InputAsset,
    InputBundle,
    InputEpisode,
)
from auto_clip.providers.base import CallContext, CallResult, ProviderError
from tests.unit.test_clip_planning import evidence as episode_evidence


class Recorder:
    async def record(self, event):
        pass


class Backend:
    def __init__(self, data):
        self.data = data
        self.requests = []

    async def generate(self, request, profile, context):
        self.requests.append(request)
        return CallResult(data=self.data, configured_model=profile.model)


def bundle_evidence():
    items = []
    for index, digest in ((2, "a" * 64), (3, "b" * 64)):
        episode = InputEpisode(
            episode_id=f"ep-{index}",
            episode_index=index,
            asset=InputAsset(
                asset_id=f"asset-{index}",
                sha256=digest,
                path=Path(f"ep-{index}.mp4"),
                original_name=f"ep-{index}.mp4",
                size_bytes=100,
            ),
        )
        source = episode_evidence()
        source = source.model_copy(
            update={
                "source_hash": digest,
                "events": source.events.model_copy(update={"source_hash": digest}),
            }
        )
        items.append(EpisodeEvidenceItem(episode=episode, evidence=source))
    return BundleEvidence(
        bundle=InputBundle(episodes=tuple(item.episode for item in items)), items=tuple(items)
    )


def anchor(index, event):
    return {
        "episode_id": f"ep-{index}",
        "source_hash": ("a" if index == 2 else "b") * 64,
        "event_id": event,
    }


def location(index, event, start, end):
    return {
        "episode_id": f"ep-{index}",
        "source_hash": ("a" if index == 2 else "b") * 64,
        "kind": "event",
        "evidence_id": event,
        "start_ms": start,
        "end_ms": end,
    }


def response(bundle):
    first, later = anchor(2, "event-1"), anchor(3, "event-1")
    refs = [anchor(index, f"event-{n}") for index in (2, 3) for n in (1, 2, 3)]
    return {
        "schema_version": "2",
        "bundle_hash": bundle.bundle.bundle_hash,
        "event_links": [
            {
                "kind": "prerequisite",
                "from_event": later,
                "to_event": first,
                "evidence": [location(2, "event-1", 0, 5000), location(3, "event-1", 0, 5000)],
            },
            {
                "kind": "payoff",
                "from_event": first,
                "to_event": later,
                "evidence": [location(2, "event-1", 0, 5000), location(3, "event-1", 0, 5000)],
            },
        ],
        "character_links": [],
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
        "uncertain": [],
    }


def run(data, bundle=None):
    from auto_clip.editing.link import link_story

    bundle = bundle or bundle_evidence()
    backend = Backend(data)
    context = CallContext(
        "job", "link", datetime.now(UTC) + timedelta(seconds=30), "arc_linking", Recorder()
    )
    profile = ModelProfile(provider="vision", model="gemini-3.8-flash", options={})
    return asyncio.run(link_story(bundle, backend, profile, context)), backend


def test_link_story_accepts_grounded_prerequisite_and_later_payoff():
    bundle = bundle_evidence()
    graph, backend = run(response(bundle), bundle)
    assert graph.bundle_hash == bundle.bundle.bundle_hash
    assert [link.kind for link in graph.event_links] == ["prerequisite", "payoff"]
    assert len(graph.arcs) == 1
    assert len(backend.requests) == 1
    request = backend.requests[0]
    assert request.role == "arc_linking"
    assert request.payload["episodes"][0]["episode_id"] == "ep-2"
    assert request.payload["episodes"][1]["source_hash"] == "b" * 64
    assert all(media.kind != "video" for media in request.media)


@pytest.mark.parametrize("has_provider_timing", [False, True])
def test_link_story_attaches_the_known_endpoint_intervals(has_provider_timing):
    bundle = bundle_evidence()
    data = response(bundle)
    if has_provider_timing:
        data["event_links"][0]["evidence"][0]["end_ms"] = 7000
    else:
        del data["event_links"][0]["evidence"]
    graph, _ = run(data, bundle)
    link = graph.event_links[0]
    assert {(loc.episode_id, loc.evidence_id) for loc in link.evidence} == {
        ("ep-2", "event-1"), ("ep-3", "event-1"),
    }
    assert all((loc.start_ms, loc.end_ms) == (0, 5000) for loc in link.evidence)


def test_chronological_wire_link_makes_the_later_event_depend_on_the_earlier_one():
    bundle = bundle_evidence()
    data = response(bundle)
    data["event_links"][0] = {
        "kind": "prerequisite", "earlier_event": anchor(2, "event-1"),
        "later_event": anchor(3, "event-1"),
    }
    graph, _ = run(data, bundle)
    prerequisite = graph.event_links[0]
    assert (prerequisite.from_event.episode_id, prerequisite.to_event.episode_id) == ("ep-3", "ep-2")


def test_cross_episode_linker_leaves_same_episode_dependencies_to_local_evidence():
    bundle = bundle_evidence()
    data = response(bundle)
    data["event_links"].insert(0, {
        "kind": "prerequisite",
        "from_event": anchor(2, "event-1"),
        "to_event": anchor(2, "event-2"),
    })
    data["event_links"].append({
        "kind": "prerequisite",
        "from_event": anchor(2, "event-3"),
        "to_event": anchor(2, "event-1"),
    })
    graph, _ = run(data, bundle)
    intra_episode = [link for link in graph.event_links
                     if link.from_event.episode_id == link.to_event.episode_id]
    assert [(link.from_event.event_id, link.to_event.event_id) for link in intra_episode] == [
        ("event-3", "event-1"),
    ]


def test_character_match_without_two_kinds_of_source_evidence_is_uncertain():
    bundle = bundle_evidence()
    character = CharacterUnknown(character_id="c1", description="Woman in blue")
    items = tuple(item.model_copy(update={"evidence": item.evidence.model_copy(update={
        "events": item.evidence.events.model_copy(update={"characters": (character,)}),
    })}) for item in bundle.items)
    bundle = bundle.model_copy(update={"items": items})
    data = response(bundle)
    data["character_links"] = [{
        "from_character": {"episode_id": "ep-2", "source_hash": "a" * 64, "character_id": "c1"},
        "to_character": {"episode_id": "ep-3", "source_hash": "b" * 64, "character_id": "c1"},
        "evidence": [location(2, "event-1", 0, 5000), location(3, "event-1", 0, 6000)],
    }]
    graph, _ = run(data, bundle)
    assert graph.character_links[0].uncertain
    assert len(graph.character_links[0].evidence) == 1
    assert len(graph.event_links) == 2


def test_bad_arc_does_not_discard_a_separate_valid_arc():
    bundle = bundle_evidence()
    data = response(bundle)
    good = data["arcs"][0]
    data["arcs"].insert(0, good | {"arc_id": "bad", "opening_event": good["highlight_event"]})
    graph, _ = run(data, bundle)
    assert [arc.arc_id for arc in graph.arcs] == [good["arc_id"]]


@pytest.mark.parametrize(
    "change",
    [
        "wrong_hash",
        "future_prerequisite",
        "missing_event",
        "fabricated_character",
        "unrelated_link_evidence",
        "opening_as_highlight",
    ],
)
def test_link_story_rejects_unverifiable_cross_episode_claims(change):
    bundle = bundle_evidence()
    data = response(bundle)
    if change == "wrong_hash":
        data["event_links"][0]["evidence"][1]["source_hash"] = "c" * 64
    elif change == "future_prerequisite":
        data["event_links"][0]["from_event"], data["event_links"][0]["to_event"] = (
            data["event_links"][0]["to_event"],
            data["event_links"][0]["from_event"],
        )
    elif change == "missing_event":
        data["arcs"][0]["event_refs"][4]["event_id"] = "invented"
    elif change == "unrelated_link_evidence":
        data["event_links"][0]["evidence"] = [
            location(2, "event-2", 5000, 10000),
            location(3, "event-2", 5000, 10000),
        ]
    elif change == "opening_as_highlight":
        data["arcs"][0]["highlight_event"] = data["arcs"][0]["opening_event"]
    else:
        data["character_links"] = [
            {
                "from_character": {
                    "episode_id": "ep-2",
                    "source_hash": "a" * 64,
                    "character_id": "same",
                },
                "to_character": {
                    "episode_id": "ep-3",
                    "source_hash": "b" * 64,
                    "character_id": "same",
                },
                "evidence": [location(2, "event-1", 0, 5000), location(3, "event-1", 0, 5000)],
            }
        ]
    with pytest.raises(ProviderError, match="story"):
        run(data, bundle)
