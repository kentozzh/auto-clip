"""Real P1 media evidence can flow through both P2 stages offline."""

import asyncio
from datetime import UTC, datetime, timedelta

from auto_clip.config import ModelProfile
from auto_clip.media.boundaries import detect_boundaries
from auto_clip.media.prepare import prepare_media
from auto_clip.models import ClipPolicy, Transcript
from auto_clip.providers.base import CallContext, CallResult
from tests.fixtures.build_media import build_media


class Recorder:
    async def record(self, event):
        pass


class Backend:
    def __init__(self, make_data):
        self.make_data = make_data
        self.requests = []

    async def generate(self, request, profile, context):
        self.requests.append(request)
        return CallResult(data=self.make_data(request), configured_model=profile.model)


def test_real_media_event_evidence_feeds_one_grounded_clip_plan(tmp_path):
    from auto_clip.editing.planning import propose_candidates
    from auto_clip.editing.understand import assemble_evidence, understand_episode

    deadline = datetime.now(UTC) + timedelta(seconds=90)
    prepared = prepare_media(
        build_media(tmp_path / "silent.mov", audio=False), tmp_path / "work", ClipPolicy(), deadline
    )
    measured = detect_boundaries(prepared, deadline)
    assert measured.shots and measured.keyframes

    def understand_data(request):
        return {
            "schema_version": "1",
            "source_hash": prepared.source.sha256,
            "subtitle_presence": "uncertain",
            "characters": [],
            "uncertain": [],
            "events": [
                {
                    "event_id": "e1",
                    "start_ms": 0,
                    "end_ms": 15000,
                    "action": "The room changes color",
                    "change": "A visual cue appears",
                    "facts": ["A scene transition is visible"],
                    "evidence": [
                        {"evidence_id": "e1", "kind": "event", "start_ms": 0, "end_ms": 15000}
                    ],
                    "prerequisite_event_ids": [],
                    "character_ids": [],
                    "relationships": [],
                    "goals": [],
                    "uncertain": [],
                    "event_types": ["visual_change"],
                    "goal": None,
                    "obstacle": None,
                    "dialogue_claims": [],
                    "opening_hook": True,
                    "highlight": True,
                    "unresolved_question": None,
                }
            ],
        }

    dims = (
        "opening_hook",
        "comprehensibility",
        "conflict_progression",
        "highlight",
        "ending_suspense",
        "continuity",
    )

    def plan_data(request):
        source_hash = prepared.source.sha256
        return {
            "schema_version": "1",
            "empty_reason": None,
            "candidates": [
                {
                    "candidate_id": "clip-1",
                    "source_hash": source_hash,
                    "segments": [
                        {
                            "start_ms": 0,
                            "end_ms": 15000,
                            "source_hash": source_hash,
                            "evidence_ids": ["e1", measured.shots[0].shot_id],
                        }
                    ],
                    "quality": {
                        "scores": {dimension: 2 for dimension in dims},
                        "evidence": [
                            {
                                "dimension": dimension,
                                "explanation": "Source anchored",
                                "locations": [
                                    {
                                        "evidence_id": "e1",
                                        "kind": "event",
                                        "start_ms": 0,
                                        "end_ms": 15000,
                                    }
                                ],
                            }
                            for dimension in dims
                        ],
                    },
                    "ranking_reason": "Visual transition with source anchor",
                    "risks": [],
                    "version": 1,
                }
            ],
        }

    async def run():
        profile = ModelProfile(provider="vision", model="gemini-3.5-flash-lite", options={})
        understanding = Backend(understand_data)
        events = await understand_episode(
            prepared,
            understanding,
            profile,
            CallContext("job", "understand", deadline, "episode_understanding", Recorder()),
        )
        evidence = assemble_evidence(
            prepared, Transcript(empty_reason="no_audio"), measured, events
        )
        assert evidence.source_duration_ms == prepared.source.duration_ms
        assert any(
            loc.evidence_id == measured.shots[0].shot_id
            for loc in evidence.events.events[0].evidence
        )
        planning = Backend(plan_data)
        batch = await propose_candidates(
            evidence,
            ClipPolicy(),
            planning,
            profile,
            CallContext("job", "plan", deadline, "edit_planning", Recorder()),
        )
        assert len(understanding.requests) == len(planning.requests) == 1
        assert understanding.requests[0].media == (prepared.proxy,)
        assert batch.candidates[0].segments[0].source_hash == prepared.source.sha256
        assert not batch.rejected

    asyncio.run(run())
