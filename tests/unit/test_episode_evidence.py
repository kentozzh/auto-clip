"""Grounded whole-episode understanding and ASR evidence reconciliation."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from auto_clip.config import ModelProfile
from auto_clip.editing.understand import EvidenceError, assemble_evidence, understand_episode
from auto_clip.models import (
    BoundaryEvidence,
    CharacterUnknown,
    ClipPolicy,
    EpisodeEvent,
    EpisodeEvents,
    MediaRef,
    MediaStream,
    MsInterval,
    PreparedAudio,
    PreparedMedia,
    PtsInterval,
    Rational,
    Shot,
    SourceAsset,
    SpeechRegion,
    StreamTimeline,
    TimelineMap,
    Transcript,
    Utterance,
    Word,
)
from auto_clip.providers.base import CallContext, CallResult
from tests.fixtures.build_media import build_media

SOURCE_HASH = "a" * 64


def media(duration_ms=32000, *, audio=True):
    video = MediaStream(
        stream_index=0,
        kind="video",
        codec="h264",
        time_base=Rational(numerator=1, denominator=1000),
    )
    return PreparedMedia(
        source=SourceAsset(
            asset_id="source",
            sha256=SOURCE_HASH,
            path=Path("source.mp4"),
            original_name="source.mp4",
            size_bytes=1000,
            streams=(video,),
            duration_ms=duration_ms,
        ),
        timeline=TimelineMap(
            common_origin=Rational(numerator=0, denominator=1),
            streams=(
                StreamTimeline(
                    stream_index=0,
                    original_time_base=Rational(numerator=1, denominator=1000),
                    normalized_time_base=Rational(numerator=1, denominator=1000),
                    points=(
                        {
                            "original_pts": {"numerator": 0, "denominator": 1},
                            "normalized_pts": {"numerator": 0, "denominator": 1},
                        },
                    ),
                ),
            ),
        ),
        audio=PreparedAudio(
            path=Path("audio.wav"), sha256="c" * 64, sample_rate=16000, channels=1, offset_ms=0
        )
        if audio
        else None,
        proxy=MediaRef(
            path=Path("proxy.mp4"), sha256="b" * 64, mime_type="video/mp4", kind="video"
        ),
    )


def event(event_id="e1", start=1000, end=3000, **changes):
    values = {
        "event_id": event_id,
        "start_ms": start,
        "end_ms": end,
        "action": "A woman opens a letter",
        "change": "She discovers a threat",
        "facts": ["The letter contains a threat"],
        "evidence": [{"evidence_id": event_id, "kind": "event", "start_ms": start, "end_ms": end}],
        "prerequisite_event_ids": [],
        "character_ids": ["c1"],
        "relationships": [],
        "goals": [],
        "uncertain": [],
        "event_types": ["threat"],
        "goal": "Learn who sent it",
        "obstacle": "Unknown sender",
        "dialogue_claims": [],
        "opening_hook": True,
        "highlight": False,
        "unresolved_question": "Who sent it?",
    }
    values.update(changes)
    return values


def response(*events):
    return {
        "schema_version": "1",
        "source_hash": SOURCE_HASH,
        "subtitle_presence": "uncertain",
        "characters": [
            {"character_id": "c1", "description": "woman in blue", "unknown_fields": ["name"]}
        ],
        "events": list(events),
        "uncertain": [],
    }


def episode_events(*events, subtitle_presence="uncertain"):
    return EpisodeEvents(
        source_hash=SOURCE_HASH,
        events=tuple(EpisodeEvent.model_validate(item) for item in events),
        characters=(
            CharacterUnknown(
                character_id="c1", description="woman in blue", unknown_fields=("name",)
            ),
        ),
        subtitle_presence=subtitle_presence,
    )


def boundaries(*, speech=False):
    return BoundaryEvidence(
        shots=(
            Shot(
                shot_id="shot-1",
                start_ms=0,
                end_ms=32000,
                pts=PtsInterval(
                    start_pts=Rational(numerator=0, denominator=1),
                    end_pts=Rational(numerator=32, denominator=1),
                ),
            ),
        ),
        speech_regions=(SpeechRegion(region_id="speech-1", start_ms=1100, end_ms=2100),)
        if speech
        else (),
    )


def spoken_transcript():
    return Transcript(
        words=(
            Word(
                word_id="w1",
                start_ms=1200,
                end_ms=1600,
                raw_text="Stay",
                display_text="Stay.",
                confidence=0.92,
                speaker_id="speaker-1",
                utterance_id="u1",
            ),
        ),
        utterances=(
            Utterance(
                utterance_id="u1",
                start_ms=1100,
                end_ms=1700,
                text="Stay.",
                word_ids=("w1",),
                speaker_id="speaker-1",
            ),
        ),
        speaker_ids=("speaker-1",),
    )


class Backend:
    def __init__(self, data):
        self.data = data
        self.requests = []

    async def generate(self, request, profile, context):
        self.requests.append((request, profile, context))
        return CallResult(data=self.data, configured_model=profile.model)


class Recorder:
    async def record(self, event):
        pass


def context(role="episode_understanding"):
    return CallContext(
        "job", "understanding-1", datetime.now(UTC) + timedelta(seconds=30), role, Recorder()
    )


def profile():
    return ModelProfile(provider="gemini", model="gemini-3.8-flash", options={})


def test_understand_episode_sends_full_video_once_and_validates_events():
    prepared = media()
    backend = Backend(response(event()))
    result = asyncio.run(understand_episode(prepared, backend, profile(), context()))
    request, _, _ = backend.requests[0]
    assert len(backend.requests) == 1
    assert request.role == "episode_understanding"
    assert request.media == (prepared.proxy,)
    assert request.payload == {
        "schema_version": "1",
        "source_hash": SOURCE_HASH,
        "duration_ms": 32000,
    }
    assert request.output_schema["properties"]["events"]["items"]["required"]
    assert result.events[0].action == "A woman opens a letter"
    assert result.source_hash == SOURCE_HASH
    assert result.subtitle_presence == "uncertain"


def test_understanding_can_reference_local_timed_asr_without_treating_it_as_proof():
    backend = Backend(response(event(dialogue_claims=["Leave now"])))
    prepared = media()
    transcript = spoken_transcript()
    extracted = asyncio.run(understand_episode(
        prepared, backend, profile(), context(), transcript=transcript,
    ))
    assert backend.requests[0][0].payload["asr_utterances"] == [
        {"start_ms": 1100, "end_ms": 1700, "text": "Stay."},
    ]
    assembled = assemble_evidence(prepared, transcript, boundaries(speech=True), extracted)
    assert assembled.events.events[0].dialogue_grounding == "conflicted"


@pytest.mark.parametrize("end_ms", [32027, 32100])
def test_understand_uses_video_end_and_only_trims_a_small_audio_tail(end_ms):
    prepared = media(duration_ms=32200).model_copy(
        update={"video_presentation": MsInterval(start_ms=0, end_ms=32000)}
    )
    backend = Backend(response(event(start=31000, end=end_ms)))
    if end_ms == 32100:
        with pytest.raises(EvidenceError, match="video presentation"):
            asyncio.run(understand_episode(prepared, backend, profile(), context()))
        return

    extracted = asyncio.run(understand_episode(prepared, backend, profile(), context()))
    assert backend.requests[0][0].payload["video_presentation"] == {"start_ms": 0, "end_ms": 32000}
    assert extracted.events[0].end_ms == extracted.events[0].evidence[0].end_ms == 32000
    assemble_evidence(prepared, spoken_transcript(), boundaries(), extracted)


def test_assembled_events_cannot_be_reused_with_another_episode():
    backend = Backend(response(event()))
    extracted = asyncio.run(understand_episode(media(), backend, profile(), context()))
    different_media = media().model_copy(
        update={"source": media().source.model_copy(update={"sha256": "f" * 64})}
    )
    with pytest.raises(EvidenceError, match="source hash"):
        assemble_evidence(
            different_media,
            Transcript(empty_reason="no_speech_detected"),
            boundaries(),
            extracted,
        )


@pytest.mark.parametrize("provider_evidence", ["omitted", "empty", "legacy"])
def test_understand_derives_provisional_self_reference_from_event_interval(provider_evidence):
    from auto_clip.editing.understand import OUTPUT_SCHEMA
    from auto_clip.providers.structured import output_validator

    observation = event()
    if provider_evidence == "legacy":
        observation["evidence"][0].update(evidence_id="model-local-reference", end_ms=3500)
    elif provider_evidence == "empty":
        observation["evidence"] = []
    else:
        del observation["evidence"]
    data = response(observation)
    output_validator(OUTPUT_SCHEMA).validate(data)
    extracted = asyncio.run(understand_episode(media(), Backend(data), profile(), context()))
    assert extracted.events[0].evidence[0].model_dump() == {
        "evidence_id": "e1", "kind": "event", "start_ms": 1000, "end_ms": 3000,
    }


def test_assembly_rejects_events_without_provenance_hash():
    unbound = episode_events(event()).model_copy(update={"source_hash": None})
    with pytest.raises(EvidenceError, match="source hash"):
        assemble_evidence(
            media(audio=False), Transcript(empty_reason="no_audio"), boundaries(), unbound
        )


def test_event_must_end_within_video_even_when_audio_runs_longer():
    tail = episode_events(event(start=31000, end=33000))
    with pytest.raises(EvidenceError, match="video presentation"):
        assemble_evidence(
            media(duration_ms=35000, audio=False),
            Transcript(empty_reason="no_audio"),
            boundaries(),
            tail,
        )


def test_gemini_response_schema_uses_supported_keywords():
    backend = Backend(response(event()))
    asyncio.run(understand_episode(media(), backend, profile(), context()))
    schema = backend.requests[0][0].output_schema
    assert schema["properties"]["schema_version"]["enum"] == ["1"]

    def walk(value):
        if isinstance(value, dict):
            assert not {"const", "pattern", "minLength"}.intersection(value)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(schema)


def test_schema_allows_omitting_optional_uncertainty_fields():
    from auto_clip.editing.understand import OUTPUT_SCHEMA
    from auto_clip.providers.structured import output_validator

    model_output = response(event())
    del model_output["characters"][0]["unknown_fields"]
    del model_output["uncertain"]
    output_validator(OUTPUT_SCHEMA).validate(model_output)


@pytest.mark.parametrize(
    "bad",
    [
        event(action=""),
        event(change=""),
        event(start=31000, end=33000),
        event(
            evidence=[{"evidence_id": "invented", "kind": "shot", "start_ms": 1000, "end_ms": 3000}]
        ),
    ],
)
def test_understanding_rejects_missing_or_ungrounded_event_facts(bad):
    backend = Backend(response(bad))
    with pytest.raises(EvidenceError) as error:
        asyncio.run(understand_episode(media(), backend, profile(), context()))
    assert error.value.code == "invalid_model_output"


def test_understanding_rejects_wrong_role_and_source_identity():
    backend = Backend(response(event()) | {"source_hash": "f" * 64})
    with pytest.raises(EvidenceError) as error:
        asyncio.run(understand_episode(media(), backend, profile(), context()))
    assert error.value.code == "invalid_model_output"
    with pytest.raises(EvidenceError) as error:
        asyncio.run(understand_episode(media(), backend, profile(), context("clip_review")))
    assert error.value.code == "configuration_invalid"
    assert len(backend.requests) == 1


def test_events_require_source_evidence_and_acyclic_dependencies():
    prepared = media()
    events = episode_events(event())
    evidence = assemble_evidence(prepared, spoken_transcript(), boundaries(speech=True), events)
    assert evidence.source_hash == SOURCE_HASH
    assert evidence.events.events[0].prerequisite_event_ids == ()
    assert {loc.evidence_id for loc in evidence.events.events[0].evidence} >= {
        "e1",
        "shot-1",
        "w1",
        "u1",
    }
    assert evidence.transcript.trustworthy
    bad = episode_events(
        event("e1", prerequisite_event_ids=["e2"]),
        event("e2", start=1000, end=3000, prerequisite_event_ids=["e1"]),
    )
    with pytest.raises(EvidenceError, match="cycle"):
        assemble_evidence(prepared, spoken_transcript(), boundaries(speech=True), bad)
    invalid = episode_events(
        event(
            evidence=[
                {"evidence_id": "fake-shot", "kind": "shot", "start_ms": 1000, "end_ms": 3000}
            ],
        )
    )
    with pytest.raises(EvidenceError, match="source-timed observation"):
        assemble_evidence(prepared, spoken_transcript(), boundaries(speech=True), invalid)


def test_unknown_character_and_conflicting_dialogue_preserves_asr():
    observed = event(
        action="A woman says Leave now",
        change="He leaves after Leave now",
        facts=["She said Leave now"],
        dialogue_claims=["Leave now"],
        relationships=[],
    )
    events = episode_events(observed)
    evidence = assemble_evidence(media(), spoken_transcript(), boundaries(speech=True), events)
    assert evidence.events.characters[0].unknown_fields == ("name",)
    assert evidence.events.events[0].relationships == ()
    assert "dialogue_conflict" in evidence.events.events[0].uncertain
    assert evidence.events.events[0].dialogue_grounding == "conflicted"
    assert evidence.events.events[0].conflicted_dialogue_claims == ("Leave now",)
    assert evidence.events.events[0].facts == ("She said Leave now",)
    assert evidence.transcript.words[0].display_text == "Stay."
    assert evidence.transcript.words[0].start_ms == 1200


def test_dialogue_needs_timed_word_inside_event_not_just_overlapping_utterance():
    transcript = Transcript(
        words=(
            Word(
                word_id="w1",
                start_ms=3100,
                end_ms=3400,
                raw_text="Stay",
                display_text="Stay.",
                confidence=0.9,
                utterance_id="u1",
            ),
        ),
        utterances=(
            Utterance(
                utterance_id="u1", start_ms=2900, end_ms=3500, text="Stay.", word_ids=("w1",)
            ),
        ),
    )
    events = episode_events(event(dialogue_claims=["Stay"]))
    measured = BoundaryEvidence(
        shots=boundaries().shots,
        speech_regions=(SpeechRegion(region_id="speech-1", start_ms=3100, end_ms=3400),),
    )
    evidence = assemble_evidence(media(), transcript, measured, events)
    assert evidence.events.events[0].dialogue_grounding == "unverified"
    assert "dialogue_unverified" in evidence.events.events[0].uncertain


def test_dialogue_match_uses_whole_timed_words():
    transcript = Transcript(
        words=(
            Word(
                word_id="w1",
                start_ms=1200,
                end_ms=1600,
                raw_text="She",
                display_text="She.",
                confidence=0.9,
                utterance_id="u1",
            ),
        ),
        utterances=(
            Utterance(utterance_id="u1", start_ms=1100, end_ms=1700, text="She.", word_ids=("w1",)),
        ),
    )
    evidence = assemble_evidence(
        media(),
        transcript,
        boundaries(speech=True),
        episode_events(event(dialogue_claims=["He"])),
    )
    assert evidence.events.events[0].dialogue_grounding == "conflicted"


@pytest.mark.parametrize(
    "changes",
    [
        {"action": 'She says "Leave now"'},
        {"change": 'He hears her shout "Leave now"'},
        {"facts": ['The woman said "Leave now"']},
    ],
)
def test_unclaimed_spoken_quote_is_not_accepted_as_grounded_fact(changes):
    events = episode_events(event(**changes))
    evidence = assemble_evidence(media(), spoken_transcript(), boundaries(speech=True), events)
    assert evidence.events.events[0].dialogue_grounding == "unverified"
    assert "dialogue_unverified" in evidence.events.events[0].uncertain


def test_quoted_visual_label_does_not_imply_dialogue():
    events = episode_events(event(action='The sign marked "EXIT" appears'))
    evidence = assemble_evidence(media(), spoken_transcript(), boundaries(speech=True), events)
    assert evidence.events.events[0].dialogue_grounding == "none"


@pytest.mark.parametrize("presence", ["present", "absent", "uncertain"])
def test_silent_reaction_is_not_discarded(presence):
    events = episode_events(
        event(
            action="A man reacts silently",
            dialogue_claims=[],
        ),
        subtitle_presence=presence,
    )
    evidence = assemble_evidence(
        media(audio=False), Transcript(empty_reason="no_audio"), boundaries(), events
    )
    assert len(evidence.events.events) == 1
    assert evidence.events.subtitle_presence == presence
    assert not evidence.transcript.trustworthy


def test_speech_with_empty_or_unusable_transcript_rejects_visual_fallback():
    events = episode_events(event())
    with pytest.raises(EvidenceError) as error:
        assemble_evidence(
            media(), Transcript(empty_reason="no_speech_detected"), boundaries(speech=True), events
        )
    assert error.value.code == "transcript_unusable"


def test_partial_asr_preserves_untranscribed_speech_for_cut_protection():
    measured = boundaries(speech=True)
    gap = SpeechRegion(region_id="speech-2", start_ms=2400, end_ms=2600)
    measured = measured.model_copy(update={"speech_regions": (*measured.speech_regions, gap)})
    evidence = assemble_evidence(
        media(), spoken_transcript(), measured, episode_events(event(dialogue_claims=["Stay"]))
    )

    assert gap in evidence.boundaries.speech_regions
    assert not evidence.transcript.trustworthy
    assert evidence.events.events[0].dialogue_grounding == "unverified"
    assert any(diagnostic.code == "asr_uncovered_speech" for diagnostic in evidence.transcript.diagnostics)


def test_video_dialogue_claim_rejects_empty_asr_even_when_vad_is_silent():
    events = episode_events(event(dialogue_claims=["You are fired"]))
    with pytest.raises(EvidenceError) as error:
        assemble_evidence(
            media(), Transcript(empty_reason="no_speech_detected"), boundaries(), events
        )
    assert error.value.code == "transcript_unusable"


@pytest.mark.parametrize("action", ['She says "You are fired"', "He says Leave now"])
def test_video_speech_report_without_claim_rejects_empty_asr(action):
    events = episode_events(event(action=action, dialogue_claims=[]))
    with pytest.raises(EvidenceError) as error:
        assemble_evidence(
            media(), Transcript(empty_reason="no_speech_detected"), boundaries(), events
        )
    assert error.value.code == "transcript_unusable"


def test_visual_sign_text_does_not_reject_silent_asr():
    events = episode_events(event(action='The sign says "EXIT"', dialogue_claims=[]))
    evidence = assemble_evidence(
        media(), Transcript(empty_reason="no_speech_detected"), boundaries(), events
    )
    assert evidence.events.events[0].dialogue_grounding == "none"


def test_future_event_cannot_be_a_prerequisite():
    events = episode_events(
        event("earlier", start=1000, end=3000, prerequisite_event_ids=["later"]),
        event("later", start=4000, end=5000),
    )
    with pytest.raises(EvidenceError, match="future prerequisite"):
        assemble_evidence(
            media(audio=False), Transcript(empty_reason="no_audio"), boundaries(), events
        )


def test_duplicate_boundary_id_cannot_erase_one_source_interval():
    first = boundaries().shots[0].model_copy(update={"end_ms": 15000})
    second = first.model_copy(update={"start_ms": 15000, "end_ms": 32000})
    duplicated = BoundaryEvidence(shots=(first, second))
    with pytest.raises(EvidenceError, match="duplicate"):
        assemble_evidence(
            media(audio=False),
            Transcript(empty_reason="no_audio"),
            duplicated,
            episode_events(event()),
        )


def test_asr_word_outside_all_speech_regions_is_not_marked_trustworthy():
    transcript = spoken_transcript()
    other = Word(
        word_id="w2",
        start_ms=2500,
        end_ms=2800,
        raw_text="Wait",
        display_text="Wait.",
        confidence=0.9,
        utterance_id="u2",
    )
    other_utterance = Utterance(
        utterance_id="u2", start_ms=2400, end_ms=2900, text="Wait.", word_ids=("w2",)
    )
    transcript = transcript.model_copy(
        update={
            "words": transcript.words + (other,),
            "utterances": transcript.utterances + (other_utterance,),
        }
    )
    evidence = assemble_evidence(
        media(), transcript, boundaries(speech=True), episode_events(event())
    )
    assert not evidence.transcript.trustworthy


def test_real_prepared_media_and_boundaries_ground_visual_event(tmp_path):
    from auto_clip.media.boundaries import detect_boundaries
    from auto_clip.media.prepare import prepare_media

    deadline = datetime.now(UTC) + timedelta(seconds=90)
    prepared = prepare_media(
        build_media(tmp_path / "silent.mov", audio=False), tmp_path / "work", ClipPolicy(), deadline
    )
    detected = detect_boundaries(prepared, deadline)
    source_hash = prepared.source.sha256
    output = response(event(start=1000, end=3000)) | {"source_hash": source_hash}
    backend = Backend(output)
    events = asyncio.run(understand_episode(prepared, backend, profile(), context()))
    evidence = assemble_evidence(prepared, Transcript(empty_reason="no_audio"), detected, events)
    assert evidence.events.events[0].start_ms == 1000
    assert any(loc.kind == "shot" for loc in evidence.events.events[0].evidence)
    assert evidence.source_hash == source_hash
