"""One audio-video understanding call, then deterministic source evidence assembly."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from auto_clip.config import MODEL_CAPABILITIES, ModelProfile
from auto_clip.models import (
    BoundaryEvidence,
    EpisodeEvent,
    EpisodeEvents,
    EpisodeEvidence,
    EvidenceLocation,
    PreparedMedia,
    Transcript,
    TranscriptDiagnostic,
)
from auto_clip.providers.base import CallContext, ModelRequest, MultimodalBackend

SCHEMA_VERSION = "1"
PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "understand.md"
_MAX_VIDEO_TAIL_OVERHANG_MS = 50


def _string(*, nullable: bool = False) -> dict[str, Any]:
    return {"type": ["string", "null"] if nullable else "string"}


def _strings() -> dict[str, Any]:
    return {"type": "array", "items": _string()}


INTERVAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "evidence_id": _string(),
        "kind": {"type": "string", "enum": ["event"]},
        "start_ms": {"type": "integer", "minimum": 0},
        "end_ms": {"type": "integer", "minimum": 1},
    },
    "required": ["evidence_id", "kind", "start_ms", "end_ms"],
}

EVENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "event_id": _string(),
        "start_ms": {"type": "integer", "minimum": 0},
        "end_ms": {"type": "integer", "minimum": 1},
        "action": _string(),
        "change": _string(),
        "facts": {"type": "array", "items": _string(), "minItems": 1},
        "evidence": {"type": "array", "items": INTERVAL_SCHEMA},
        "prerequisite_event_ids": _strings(),
        "character_ids": _strings(),
        "relationships": _strings(),
        "goals": _strings(),
        "uncertain": _strings(),
        "event_types": _strings(),
        "goal": _string(nullable=True),
        "obstacle": _string(nullable=True),
        "dialogue_claims": _strings(),
        "opening_hook": {"type": "boolean"},
        "highlight": {"type": "boolean"},
        "unresolved_question": _string(nullable=True),
    },
    "required": ["event_id", "start_ms", "end_ms", "action", "change", "facts"],
}

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "string", "enum": [SCHEMA_VERSION]},
        "source_hash": {"type": "string"},
        "subtitle_presence": {"type": "string", "enum": ["present", "absent", "uncertain"]},
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "character_id": _string(),
                    "description": _string(),
                    "unknown_fields": _strings(),
                },
                "required": ["character_id", "description"],
            },
        },
        "events": {"type": "array", "items": EVENT_SCHEMA},
        "uncertain": _strings(),
    },
    "required": [
        "schema_version",
        "source_hash",
        "subtitle_presence",
        "characters",
        "events",
    ],
}


class EvidenceError(ValueError):
    """Safe stage failure for invalid model output or unusable source evidence."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.stage = (
            "episode_understanding" if code != "transcript_unusable" else "evidence_assembly"
        )


def _invalid(message: str) -> EvidenceError:
    return EvidenceError("invalid_model_output", message)


def _inside(start: int, end: int, outer_start: int, outer_end: int) -> bool:
    return outer_start <= start < end <= outer_end


def _overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> tuple[int, int] | None:
    start, end = max(a_start, b_start), min(a_end, b_end)
    return (start, end) if start < end else None


def _validate_event_shape(events: EpisodeEvents, duration_ms: int, *, provisional: bool) -> None:
    ids = {item.event_id for item in events.events}
    if len(ids) != len(events.events):
        raise _invalid("Event IDs must be unique")
    characters = {item.character_id for item in events.characters}
    if len(characters) != len(events.characters):
        raise _invalid("Character IDs must be unique")
    for item in events.events:
        if item.action is None or item.change is None:
            raise _invalid("Every event requires an action and change")
        if item.end_ms > duration_ms:
            raise _invalid("Event source interval exceeds the episode")
        if set(item.character_ids) - characters:
            raise _invalid("Event references an unknown character ID")
        if set(item.prerequisite_event_ids) - ids:
            raise _invalid("Event references an unknown prerequisite")
        if not any(
            loc.kind == "event"
            and loc.evidence_id == item.event_id
            and _inside(loc.start_ms, loc.end_ms, item.start_ms, item.end_ms)
            for loc in item.evidence
        ):
            raise _invalid("Event lacks its source-timed observation")
        for loc in item.evidence:
            if loc.end_ms > duration_ms or not _inside(
                loc.start_ms, loc.end_ms, item.start_ms, item.end_ms
            ):
                raise _invalid("Event evidence interval is outside its source event")
            if provisional and (loc.kind != "event" or loc.evidence_id != item.event_id):
                raise _invalid("Unresolved model evidence ID or kind")
    colors: dict[str, int] = {}
    by_id = {item.event_id: item for item in events.events}

    def visit(event_id: str) -> None:
        color = colors.get(event_id, 0)
        if color == 1:
            raise _invalid("Event prerequisite cycle")
        if color == 2:
            return
        colors[event_id] = 1
        for earlier in by_id[event_id].prerequisite_event_ids:
            if by_id[earlier].start_ms > by_id[event_id].start_ms:
                raise _invalid("Event has a future prerequisite")
            visit(earlier)
        colors[event_id] = 2

    for event_id in ids:
        visit(event_id)


async def understand_episode(
    media: PreparedMedia,
    backend: MultimodalBackend,
    profile: ModelProfile,
    context: CallContext,
    *,
    transcript: Transcript | None = None,
) -> EpisodeEvents:
    """Extract provisional events from one full-length audio-video proxy request."""
    capability = MODEL_CAPABILITIES.get(profile.model)
    if (
        context.role != "episode_understanding"
        or capability is None
        or "episode_understanding" not in capability.roles
        or not capability.audio_video
        or media.proxy.kind != "video"
        or not media.proxy.mime_type.startswith("video/")
    ):
        raise EvidenceError("configuration_invalid", "Invalid episode understanding role or media")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source_hash": media.source.sha256,
        "duration_ms": media.source.duration_ms,
    }
    if media.video_presentation is not None:
        payload["video_presentation"] = media.video_presentation.model_dump(mode="json")
    if transcript is not None and transcript.utterances:
        payload["asr_utterances"] = [
            {"start_ms": entry.start_ms, "end_ms": entry.end_ms, "text": entry.text}
            for entry in transcript.utterances
        ]
    request = ModelRequest(
        role="episode_understanding",
        prompt=PROMPT.read_text(encoding="utf-8"),
        media=(media.proxy,),
        payload=payload,
        output_schema=OUTPUT_SCHEMA,
    )
    result = await backend.generate(request, profile, context)
    data = result.data
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise _invalid("Wrong episode event schema version")
    if data.get("source_hash") != media.source.sha256:
        raise _invalid("Episode event source hash differs from media")
    try:
        normalized = []
        for item in data["events"]:
            canonical = {
                "evidence_id": item["event_id"],
                "kind": "event",
                "start_ms": item["start_ms"],
                "end_ms": item["end_ms"],
            }
            # Never promote a model-local observation ID to a measured evidence reference.
            if any(point["kind"] != "event" for point in item.get("evidence", [])):
                raise _invalid("Unresolved model evidence kind")
            normalized.append(item | {"evidence": [canonical]})
        fields = {key: value for key, value in data.items() if key != "schema_version"}
        events = EpisodeEvents.model_validate(fields | {"events": normalized})
    except (ValidationError, TypeError, KeyError, AttributeError):
        raise _invalid("Malformed structured episode events") from None
    _validate_event_shape(events, media.source.duration_ms, provisional=True)
    if media.video_presentation is not None:
        limit = media.video_presentation.end_ms
        bounded = []
        for event in events.events:
            if event.end_ms <= limit:
                bounded.append(event)
                continue
            if (
                event.end_ms - limit > _MAX_VIDEO_TAIL_OVERHANG_MS
                or event.start_ms >= limit
                or any(location.start_ms >= limit for location in event.evidence)
            ):
                raise _invalid("Event exceeds video presentation")
            bounded.append(event.model_copy(update={
                "end_ms": limit,
                "evidence": tuple(
                    location.model_copy(update={"end_ms": min(location.end_ms, limit)})
                    for location in event.evidence
                ),
            }))
        events = events.model_copy(update={"events": tuple(bounded)})
    return events


def _validate_transcript(
    media: PreparedMedia, transcript: Transcript, boundaries: BoundaryEvidence
) -> Transcript:
    duration = media.source.duration_ms
    if any(item.severity == "error" for item in transcript.diagnostics):
        raise EvidenceError("transcript_unusable", "ASR reported an unusable transcript")
    if transcript.empty_reason:
        if transcript.empty_reason not in {"no_audio", "no_speech", "no_speech_detected"}:
            raise EvidenceError("transcript_unusable", "Unknown empty ASR result")
        if (transcript.empty_reason == "no_audio") != (media.audio is None):
            raise EvidenceError(
                "transcript_unusable", "Empty ASR result conflicts with audio presence"
            )
        if boundaries.speech_regions:
            raise EvidenceError("transcript_unusable", "Speech exists but ASR has no timed words")
        return transcript.model_copy(update={"trustworthy": False})
    if media.audio is None or not transcript.words or not transcript.utterances:
        raise EvidenceError("transcript_unusable", "ASR words lack usable audio or utterances")
    word_ids = {word.word_id for word in transcript.words}
    utterance_ids = {item.utterance_id for item in transcript.utterances}
    if len(word_ids) != len(transcript.words) or len(utterance_ids) != len(transcript.utterances):
        raise EvidenceError("transcript_unusable", "ASR timing IDs are duplicated")
    for word in transcript.words:
        if word.end_ms > duration or word.utterance_id not in utterance_ids:
            raise EvidenceError(
                "transcript_unusable", "ASR word timing or utterance reference is invalid"
            )
    for utterance in transcript.utterances:
        if utterance.end_ms > duration or set(utterance.word_ids) - word_ids:
            raise EvidenceError(
                "transcript_unusable", "ASR utterance timing or word reference is invalid"
            )
        if any(
            not _inside(word.start_ms, word.end_ms, utterance.start_ms, utterance.end_ms)
            for word in transcript.words
            if word.word_id in utterance.word_ids
        ):
            raise EvidenceError("transcript_unusable", "ASR word falls outside its utterance")
    uncovered = sum(
        not any(
            _overlap(region.start_ms, region.end_ms, word.start_ms, word.end_ms)
            for word in transcript.words
        )
        for region in boundaries.speech_regions
    )
    if uncovered and uncovered == len(boundaries.speech_regions):
        raise EvidenceError("transcript_unusable", "Speech region has no usable ASR words")
    diagnostics = transcript.diagnostics
    if uncovered:
        diagnostics += (TranscriptDiagnostic(
            code="asr_uncovered_speech",
            message=f"{uncovered} detected speech regions have no timed words",
            severity="warning",
        ),)
    trustworthy = (
        bool(boundaries.speech_regions)
        and all(
            any(
                _overlap(region.start_ms, region.end_ms, word.start_ms, word.end_ms)
                for region in boundaries.speech_regions
            )
            for word in transcript.words
        )
        and not any(item.severity == "warning" for item in diagnostics)
    )
    return transcript.model_copy(update={"trustworthy": trustworthy, "diagnostics": diagnostics})


def _normalized_words(text: str) -> str:
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def _contains_phrase(text: str, phrase: str) -> bool:
    return bool(phrase) and f" {phrase} " in f" {text} "


_SPEECH_REPORT_PATTERN = (
    r"\b(?:he|she|they|him|her|someone|person|woman|man|boy|girl|voice|"
    r"speaker|character|mother|father)\b(?:\s+\w+){0,3}\s+"
    r"(?:say|says|said|shout|shouts|shouted|whisper|whispers|whispered|"
    r"ask|asks|asked|reply|replies|replied|yell|yells|yelled|tell|tells|told)\b"
)
_SPEECH_REPORT = re.compile(_SPEECH_REPORT_PATTERN, flags=re.IGNORECASE)
_SPOKEN_QUOTE = re.compile(
    _SPEECH_REPORT_PATTERN + r'[^.!?"“‘]{0,32}["“‘]([^"”’]+)["”’]',
    flags=re.IGNORECASE,
)


def _event_reports_speech(event: EpisodeEvent) -> bool:
    return any(
        _SPEECH_REPORT.search(field)
        for field in (event.action or "", event.change or "", *event.facts)
    )


def _unclaimed_spoken_quote(event: EpisodeEvent) -> bool:
    if not event.dialogue_claims:
        return _event_reports_speech(event)
    claimed = {_normalized_words(claim) for claim in event.dialogue_claims}
    fields = (event.action or "", event.change or "", *event.facts)
    return any(
        _normalized_words(match.group(1)) not in claimed
        for field in fields
        for match in _SPOKEN_QUOTE.finditer(field)
    )


def _dialogue_grounding(event: EpisodeEvent, transcript: Transcript) -> tuple[str, tuple[str, ...]]:
    if not event.dialogue_claims:
        return ("unverified", ()) if _unclaimed_spoken_quote(event) else ("none", ())
    utterances = [
        item
        for item in transcript.utterances
        if _overlap(item.start_ms, item.end_ms, event.start_ms, event.end_ms)
    ]
    if not utterances:
        return "unverified", ()
    words = {word.word_id: word for word in transcript.words}
    spoken = [_normalized_words(item.text) for item in utterances]
    timed = [
        _normalized_words(
            " ".join(
                words[word_id].display_text
                for word_id in item.word_ids
                if _inside(
                    words[word_id].start_ms,
                    words[word_id].end_ms,
                    event.start_ms,
                    event.end_ms,
                )
            )
        )
        for item in utterances
    ]
    conflicted = []
    unverified = False
    for claim in event.dialogue_claims:
        normalized = _normalized_words(claim)
        if any(_contains_phrase(text, normalized) for text in timed):
            continue
        if any(_contains_phrase(text, normalized) for text in spoken):
            unverified = True
        else:
            conflicted.append(claim)
    if conflicted:
        return "conflicted", tuple(conflicted)
    if unverified or _unclaimed_spoken_quote(event) or not transcript.trustworthy:
        return "unverified", ()
    return "supported", ()


def assemble_evidence(
    media: PreparedMedia,
    transcript: Transcript,
    boundaries: BoundaryEvidence,
    events: EpisodeEvents,
) -> EpisodeEvidence:
    """Resolve IDs and source intervals; reconcile speech without rewriting ASR."""
    duration = media.source.duration_ms
    if events.source_hash != media.source.sha256:
        raise _invalid("Event source hash differs from prepared media")
    _validate_event_shape(events, duration, provisional=False)
    for shot in boundaries.shots:
        if shot.end_ms > duration:
            raise _invalid("Shot interval exceeds episode source")
    for region in boundaries.speech_regions:
        if region.end_ms > duration:
            raise _invalid("Speech interval exceeds episode source")
    for frame in boundaries.keyframes:
        if frame.time_ms >= duration:
            raise _invalid("Keyframe time exceeds episode source")
    video_end = max(
        [shot.end_ms for shot in boundaries.shots]
        + [frame.time_ms + 1 for frame in boundaries.keyframes],
        default=0,
    )
    if any(event.end_ms > video_end for event in events.events):
        raise _invalid("Event exceeds video presentation")
    boundary_ids = [item.shot_id for item in boundaries.shots]
    boundary_ids += [item.region_id for item in boundaries.speech_regions]
    boundary_ids += [item.frame_id for item in boundaries.keyframes]
    if len(boundary_ids) != len(set(boundary_ids)):
        raise _invalid("Boundary evidence contains a duplicate ID")
    transcript = _validate_transcript(media, transcript, boundaries)
    if transcript.empty_reason and any(
        event.dialogue_claims or _event_reports_speech(event) for event in events.events
    ):
        raise EvidenceError("transcript_unusable", "Video speech report has no timed ASR words")
    source_items = {
        "word": {item.word_id: item for item in transcript.words},
        "utterance": {item.utterance_id: item for item in transcript.utterances},
        "shot": {item.shot_id: item for item in boundaries.shots},
        "keyframe": {item.frame_id: item for item in boundaries.keyframes},
        "event": {item.event_id: item for item in events.events},
    }
    all_ids = [key for items in source_items.values() for key in items]
    if len(all_ids) != len(set(all_ids)):
        raise _invalid("Evidence IDs must be unique across kinds")
    assembled = []
    for event in events.events:
        for loc in event.evidence:
            source = source_items.get(loc.kind, {}).get(loc.evidence_id)
            if source is None:
                raise _invalid("Event references an unknown evidence ID or kind")
            if loc.kind == "keyframe":
                valid = loc.start_ms <= source.time_ms < loc.end_ms
            else:
                valid = _inside(loc.start_ms, loc.end_ms, source.start_ms, source.end_ms)
            if not valid:
                raise _invalid("Evidence time differs from referenced source")
        locations = list(event.evidence)
        for kind in ("shot", "word", "utterance"):
            for evidence_id, source in source_items[kind].items():
                interval = _overlap(event.start_ms, event.end_ms, source.start_ms, source.end_ms)
                if interval and not any(
                    loc.kind == kind and loc.evidence_id == evidence_id for loc in locations
                ):
                    locations.append(
                        EvidenceLocation(
                            evidence_id=evidence_id,
                            kind=kind,
                            start_ms=interval[0],
                            end_ms=interval[1],
                        )
                    )
        for evidence_id, frame in source_items["keyframe"].items():
            if event.start_ms <= frame.time_ms < event.end_ms and not any(
                loc.kind == "keyframe" and loc.evidence_id == evidence_id for loc in locations
            ):
                locations.append(
                    EvidenceLocation(
                        evidence_id=evidence_id,
                        kind="keyframe",
                        start_ms=frame.time_ms,
                        end_ms=frame.time_ms + 1,
                    )
                )
        if not any(loc.kind in {"shot", "word", "utterance", "keyframe"} for loc in locations):
            raise _invalid("Event lacks independent source evidence")
        uncertain = list(event.uncertain)
        dialogue_grounding, conflicted_claims = _dialogue_grounding(event, transcript)
        marker = {
            "conflicted": "dialogue_conflict",
            "unverified": "dialogue_unverified",
        }.get(dialogue_grounding)
        if marker and marker not in uncertain:
            uncertain.append(marker)
        assembled.append(
            event.model_copy(
                update={
                    "evidence": tuple(locations),
                    "uncertain": tuple(uncertain),
                    "dialogue_grounding": dialogue_grounding,
                    "conflicted_dialogue_claims": conflicted_claims,
                }
            )
        )
    return EpisodeEvidence(
        source_hash=media.source.sha256,
        source_duration_ms=duration,
        timeline=media.timeline,
        transcript=transcript,
        boundaries=boundaries,
        events=events.model_copy(update={"events": tuple(assembled)}),
    )
