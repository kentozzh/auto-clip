"""Offline planning contract tests: the only fake is the external model call."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from auto_clip.config import ModelProfile
from auto_clip.models import ClipCandidate, ClipPolicy, EpisodeEvidence, RepairInstruction
from auto_clip.providers.base import CallContext, CallResult, ProviderError

SOURCE_HASH = "a" * 64


class RecordingBackend:
    def __init__(self, data):
        self.data = data
        self.requests = []

    async def generate(self, request, profile, context):
        self.requests.append((request, profile, context))
        return CallResult(data=self.data, configured_model=profile.model)


def evidence():
    return EpisodeEvidence.model_validate(
        {
            "source_hash": SOURCE_HASH,
            "source_duration_ms": 15000,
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
            "transcript": {
                "words": [
                    {
                        "word_id": "word-1",
                        "raw_text": "Wait",
                        "display_text": "Wait",
                        "start_ms": 1000,
                        "end_ms": 1500,
                        "confidence": 0.99,
                        "utterance_id": "utt-1",
                    }
                ],
                "utterances": [
                    {
                        "utterance_id": "utt-1",
                        "text": "Wait",
                        "word_ids": ["word-1"],
                        "start_ms": 1000,
                        "end_ms": 2000,
                    }
                ],
                "trustworthy": True,
            },
            "boundaries": {
                "shots": [
                    {
                        "shot_id": f"shot-{i}",
                        "start_ms": i * 5000,
                        "end_ms": (i + 1) * 5000,
                        "pts": {
                            "start_pts": {"numerator": i * 5, "denominator": 1},
                            "end_pts": {"numerator": (i + 1) * 5, "denominator": 1},
                        },
                    }
                    for i in range(3)
                ]
            },
            "events": {
                "subtitle_presence": "absent",
                "events": [
                    {
                        "event_id": "event-1",
                        "start_ms": 0,
                        "end_ms": 5000,
                        "facts": ["A stranger warns her."],
                        "evidence": [
                            {
                                "evidence_id": "utt-1",
                                "kind": "utterance",
                                "start_ms": 1000,
                                "end_ms": 2000,
                            }
                        ],
                    },
                    {
                        "event_id": "event-2",
                        "start_ms": 5000,
                        "end_ms": 10000,
                        "facts": ["She finds the hidden letter."],
                        "prerequisite_event_ids": ["event-1"],
                        "evidence": [
                            {
                                "evidence_id": "shot-1",
                                "kind": "shot",
                                "start_ms": 5000,
                                "end_ms": 10000,
                            }
                        ],
                    },
                    {
                        "event_id": "event-3",
                        "start_ms": 10000,
                        "end_ms": 15000,
                        "facts": ["The stranger reaches for the letter."],
                        "prerequisite_event_ids": ["event-2"],
                        "evidence": [
                            {
                                "evidence_id": "shot-2",
                                "kind": "shot",
                                "start_ms": 10000,
                                "end_ms": 15000,
                            }
                        ],
                    },
                ],
            },
        }
    )


def quality(scores=None):
    scores = scores or {
        "opening_hook": 2,
        "comprehensibility": 2,
        "conflict_progression": 2,
        "highlight": 2,
        "ending_suspense": 2,
        "continuity": 2,
    }
    return {
        "scores": scores,
        "evidence": [
            {
                "dimension": dimension,
                "explanation": f"The source supports {dimension}.",
                "locations": [
                    {"evidence_id": "event-1", "kind": "event", "start_ms": 0, "end_ms": 5000}
                ],
            }
            for dimension in scores
        ],
    }


def candidate(candidate_id="c1", segments=None, *, scores=None, source_hash=SOURCE_HASH, version=1):
    segments = segments or [(0, 15000, ["event-1", "event-2", "event-3", "shot-0"])]
    return {
        "candidate_id": candidate_id,
        "source_hash": source_hash,
        "segments": [
            {"start_ms": start, "end_ms": end, "source_hash": source_hash, "evidence_ids": ids}
            for start, end, ids in segments
        ],
        "quality": quality(scores),
        "ranking_reason": "Immediate warning, reveal, unresolved reach.",
        "risks": [],
        "version": version,
    }


def repair_instruction(
    *, allowed_start=0, base_segments=None, editable_indices=(0,), message="Fix this cut"
):
    base = ClipCandidate.model_validate(candidate(segments=base_segments) | {"rank": 1})
    return RepairInstruction.model_validate(
        {
            "candidate_id": "c1",
            "version": 2,
            "base_candidate": base,
            "editable_segment_indices": editable_indices,
            "defects": [
                {
                    "code": "candidate_invalid",
                    "stage": "clip_review",
                    "message": message,
                    "category": "boundary",
                }
            ],
            "allowed_source_ranges": [
                {
                    "start_ms": allowed_start,
                    "end_ms": 15000,
                    "source_hash": SOURCE_HASH,
                    "evidence_ids": ["event-1", "shot-0"],
                }
            ],
        }
    )


def run(data, *, repair=None, policy=None, episode=None):
    from auto_clip.editing.planning import propose_candidates

    backend = RecordingBackend(data)
    profile = ModelProfile(
        provider="vision",
        model="gemini-3.8-flash",
        options={"thinking_level": "low", "video_fps": 1.0, "max_output_tokens": 2000},
    )
    context = CallContext(
        job_id="job-1",
        logical_call_id="plan-1",
        deadline_at=datetime.now(UTC) + timedelta(minutes=5),
        role="edit_planning",
        recorder=None,
    )
    result = asyncio.run(
        propose_candidates(
            episode or evidence(), policy or ClipPolicy(), backend, profile, context, repair=repair
        )
    )
    return result, backend


def test_one_call_produces_at_most_three_plans():
    result, backend = run(
        {"schema_version": "1", "candidates": [candidate()], "empty_reason": None}
    )
    assert len(backend.requests) == 1
    assert len(result.candidates) == 1
    assert result.candidates[0].segments[0].evidence_ids == (
        "event-1",
        "event-2",
        "event-3",
        "shot-0",
    )
    request = backend.requests[0][0]
    assert request.role == "edit_planning"
    assert request.payload["source_hash"] == SOURCE_HASH
    assert request.payload["schema_version"] == "1"
    assert request.output_schema["type"] == "object"


def test_plan_preserves_dependencies_and_order():
    bad = candidate("missing-prerequisite", [(5000, 10000, ["event-2", "shot-1"])])
    reverse = candidate(
        "reverse", [(10000, 15000, ["event-3", "shot-2"]), (0, 5000, ["event-1", "shot-0"])]
    )
    good = candidate("good", [(0, 10000, ["event-1", "event-2", "shot-0"])])
    result, _ = run(
        {"schema_version": "1", "candidates": [bad, reverse, good], "empty_reason": None}
    )
    assert [c.candidate_id for c in result.candidates] == ["good"]
    assert {r.candidate_id for r in result.rejected} == {"missing-prerequisite", "reverse"}
    reasons = " ".join(p.message for r in result.rejected for p in r.reasons)
    assert "event-1" in reasons
    assert "order" in reasons or "overlap" in reasons


def test_repair_is_targeted_and_versioned():
    repair = repair_instruction(message="Opening starts too late")
    result, backend = run(
        {
            "schema_version": "1",
            "candidates": [
                candidate(version=2),
                candidate("other", version=2),
            ],
            "empty_reason": None,
        },
        repair=repair,
    )
    assert [c.candidate_id for c in result.candidates] == ["c1"]
    assert result.candidates[0].version == 2
    assert [r.candidate_id for r in result.rejected] == ["other"]
    request = backend.requests[0][0]
    assert request.payload["repair"]["candidate_id"] == "c1"
    assert request.payload["repair"]["defects"][0]["message"] == "Opening starts too late"


def test_invalid_candidate_ranges_and_unknown_evidence_are_rejected():
    result, _ = run(
        {
            "schema_version": "1",
            "candidates": [
                candidate("out-of-bounds", [(0, 16000, ["event-1", "shot-0"])]),
                candidate("unknown-reference", [(0, 5000, ["imaginary"])]),
            ],
            "empty_reason": None,
        }
    )
    assert result.candidates == ()
    assert len(result.rejected) == 2
    assert "16000" in result.rejected[0].reasons[0].message
    assert "imaginary" in result.rejected[1].reasons[0].message
    assert result.empty_reason is not None


def test_hard_narrative_flaw_rejected_even_with_other_high_scores():
    scores = quality()["scores"] | {"comprehensibility": 1}
    result, _ = run(
        {"schema_version": "1", "candidates": [candidate(scores=scores)], "empty_reason": None}
    )
    assert result.candidates == ()
    assert "comprehensibility" in result.rejected[0].reasons[0].message


def test_sorting_prefers_hook_then_fewer_segments_without_length_reward():
    lower_hook = candidate("lower-hook", scores=quality()["scores"] | {"opening_hook": 1})
    split = candidate(
        "split", [(0, 5000, ["event-1", "shot-0"]), (5000, 15000, ["event-2", "event-3", "shot-1"])]
    )
    single = candidate("single")
    result, _ = run(
        {"schema_version": "1", "candidates": [lower_hook, split, single], "empty_reason": None}
    )
    assert [c.candidate_id for c in result.candidates] == ["single", "split", "lower-hook"]
    assert [c.rank for c in result.candidates] == [1, 2, 3]


def test_empty_content_is_distinct_from_malformed_output():
    result, _ = run(
        {"schema_version": "1", "candidates": [], "empty_reason": "No grounded dramatic arc."}
    )
    assert result.candidates == ()
    assert result.empty_reason == "No grounded dramatic arc."
    with pytest.raises(ProviderError) as error:
        run({"schema_version": "1", "candidates": "not a list", "empty_reason": None})
    assert error.value.code == "invalid_model_output"


def test_repair_cannot_leave_allowed_source_ranges():
    repair = repair_instruction(allowed_start=5000)
    result, _ = run(
        {"schema_version": "1", "candidates": [candidate(version=2)], "empty_reason": None},
        repair=repair,
    )
    assert result.candidates == ()
    assert "allowed" in result.rejected[0].reasons[0].message


def test_candidate_without_dramatic_event_is_rejected():
    result, _ = run(
        {
            "schema_version": "1",
            "candidates": [candidate(segments=[(0, 5000, ["shot-0"])])],
            "empty_reason": None,
        }
    )
    assert result.candidates == ()
    assert "event" in " ".join(p.message for p in result.rejected[0].reasons)


def test_policy_candidate_limit_is_enforced_after_quality_order():
    one = ClipPolicy(max_candidates=1)
    lower_hook = candidate("lower-hook", scores=quality()["scores"] | {"opening_hook": 1})
    higher_hook = candidate("higher-hook")
    result, _ = run(
        {"schema_version": "1", "candidates": [lower_hook, higher_hook], "empty_reason": None},
        policy=one,
    )
    assert [c.candidate_id for c in result.candidates] == ["higher-hook"]
    assert result.rejected[0].candidate_id == "lower-hook"
    assert "max_candidates" in result.rejected[0].reasons[0].message


def test_too_many_segments_is_a_candidate_rejection():
    result, _ = run(
        {
            "schema_version": "1",
            "candidates": [
                candidate(
                    segments=[
                        (0, 3000, ["event-1", "shot-0"]),
                        (3000, 5000, ["event-1", "shot-0"]),
                        (5000, 10000, ["event-2", "shot-1"]),
                        (10000, 15000, ["event-3", "shot-2"]),
                    ]
                )
            ],
            "empty_reason": None,
        }
    )
    assert result.candidates == ()
    assert "max_segments" in " ".join(p.message for p in result.rejected[0].reasons)


def test_duration_over_policy_is_rejected_even_when_within_source():
    policy = ClipPolicy(max_duration_ms=9000, preferred_duration_ms=(1000, 9000))
    result, _ = run(
        {"schema_version": "1", "candidates": [candidate()], "empty_reason": None}, policy=policy
    )
    assert result.candidates == ()
    assert "max_duration_ms" in " ".join(p.message for p in result.rejected[0].reasons)


@pytest.mark.parametrize(
    "changed",
    [
        [(0, 4000, ["event-1", "shot-0"]), (5000, 15000, ["event-2", "event-3", "shot-1"])],
        [
            (0, 5000, ["event-1", "shot-0", "word-1"]),
            (5000, 15000, ["event-2", "event-3", "shot-1"]),
        ],
    ],
)
def test_repair_rejects_changes_to_uneditable_range_or_references(changed):
    base_segments = [
        (0, 5000, ["event-1", "shot-0"]),
        (5000, 15000, ["event-2", "event-3", "shot-1"]),
    ]
    repair = repair_instruction(base_segments=base_segments, editable_indices=(1,))
    result, _ = run(
        {
            "schema_version": "1",
            "candidates": [candidate(segments=changed, version=2)],
            "empty_reason": None,
        },
        repair=repair,
    )
    assert result.candidates == ()
    assert "non-editable" in " ".join(p.message for p in result.rejected[0].reasons)


def test_repair_accepts_change_to_editable_segment_only():
    base_segments = [
        (0, 5000, ["event-1", "shot-0"]),
        (5000, 15000, ["event-2", "event-3", "shot-1"]),
    ]
    repair = repair_instruction(base_segments=base_segments, editable_indices=(1,))
    changed = [base_segments[0], (5000, 14000, ["event-2", "event-3", "shot-1"])]
    result, _ = run(
        {
            "schema_version": "1",
            "candidates": [candidate(segments=changed, version=2)],
            "empty_reason": None,
        },
        repair=repair,
    )
    assert [c.candidate_id for c in result.candidates] == ["c1"]


def test_quality_highlight_event_requires_its_prerequisite():
    proposal = candidate(
        segments=[
            (0, 5000, ["event-1", "shot-0"]),
            (10000, 12000, ["shot-2"]),
        ]
    )
    proposal["quality"]["evidence"][3]["locations"] = [
        {"evidence_id": "event-3", "kind": "event", "start_ms": 10000, "end_ms": 12000}
    ]
    result, _ = run({"schema_version": "1", "candidates": [proposal], "empty_reason": None})
    assert result.candidates == ()
    assert "event-2" in " ".join(p.message for p in result.rejected[0].reasons)


def test_retained_event_requires_its_prerequisite_even_if_not_cited():
    proposal = candidate(
        segments=[
            (0, 5000, ["event-1", "shot-0"]),
            (10000, 15000, ["shot-2"]),
        ]
    )
    result, _ = run({"schema_version": "1", "candidates": [proposal], "empty_reason": None})
    assert result.candidates == ()
    assert "event-2" in " ".join(p.message for p in result.rejected[0].reasons)


def test_provider_schema_uses_supported_keywords_and_local_validation_remains_strict():
    result, backend = run(
        {"schema_version": "1", "candidates": [], "empty_reason": "No supported arc"}
    )
    assert result.candidates == ()
    schema = backend.requests[0][0].output_schema

    def keys(value):
        if isinstance(value, dict):
            for key, child in value.items():
                yield key
                yield from keys(child)
        elif isinstance(value, list):
            for child in value:
                yield from keys(child)

    assert not {"const", "pattern", "exclusiveMinimum", "minLength"}.intersection(keys(schema))
    malformed = candidate(source_hash="not-a-sha256")
    with pytest.raises(ProviderError) as error:
        run({"schema_version": "1", "candidates": [malformed], "empty_reason": None})
    assert error.value.code == "invalid_model_output"


@pytest.mark.parametrize("grounding", ["conflicted", "unverified"])
def test_dialogue_uncertain_event_cannot_ground_candidate(grounding):
    source = evidence().model_dump(mode="json")
    source["events"]["events"][0]["dialogue_grounding"] = grounding
    episode = EpisodeEvidence.model_validate(source)
    result, _ = run(
        {"schema_version": "1", "candidates": [candidate()], "empty_reason": None}, episode=episode
    )
    assert result.candidates == ()
    assert "event-1" in " ".join(p.message for p in result.rejected[0].reasons)


def test_quality_location_must_be_contained_in_actual_evidence_and_retained_source():
    proposal = candidate()
    proposal["quality"]["evidence"][3]["locations"] = [
        {"evidence_id": "event-1", "kind": "event", "start_ms": 4999, "end_ms": 15000}
    ]
    result, _ = run({"schema_version": "1", "candidates": [proposal], "empty_reason": None})
    assert result.candidates == ()
    assert "event-1" in " ".join(p.message for p in result.rejected[0].reasons)


def test_audio_after_video_presentation_cannot_extend_clip_source_bound():
    source = evidence().model_dump(mode="json")
    source["source_duration_ms"] = 32000
    source["boundaries"]["shots"].append(
        {
            "shot_id": "shot-3",
            "start_ms": 15000,
            "end_ms": 20000,
            "pts": {
                "start_pts": {"numerator": 15, "denominator": 1},
                "end_pts": {"numerator": 20, "denominator": 1},
            },
        }
    )
    source["transcript"]["words"].append(
        {
            "word_id": "word-2",
            "raw_text": "Later",
            "display_text": "Later",
            "start_ms": 25000,
            "end_ms": 26000,
            "confidence": 0.99,
        }
    )
    source["events"]["events"].append(
        {
            "event_id": "event-4",
            "start_ms": 25000,
            "end_ms": 26000,
            "facts": ["Audio continues after the video stops."],
            "evidence": [
                {"evidence_id": "word-2", "kind": "word", "start_ms": 25000, "end_ms": 26000}
            ],
        }
    )
    proposal = candidate(segments=[(25000, 26000, ["event-4", "word-2"])])
    for assessment in proposal["quality"]["evidence"]:
        assessment["locations"] = [
            {"evidence_id": "event-4", "kind": "event", "start_ms": 25000, "end_ms": 26000}
        ]
    result, _ = run(
        {"schema_version": "1", "candidates": [proposal], "empty_reason": None},
        episode=EpisodeEvidence.model_validate(source),
    )
    assert result.candidates == ()
    assert "20000" in " ".join(p.message for p in result.rejected[0].reasons)


def test_no_video_observation_cannot_use_audio_as_source_bound():
    source = evidence().model_dump(mode="json")
    source["boundaries"]["shots"] = []
    result, _ = run(
        {
            "schema_version": "1",
            "candidates": [candidate(segments=[(0, 5000, ["event-1", "word-1"])])],
            "empty_reason": None,
        },
        episode=EpisodeEvidence.model_validate(source),
    )
    assert result.candidates == ()
    assert "video" in " ".join(p.message for p in result.rejected[0].reasons)
