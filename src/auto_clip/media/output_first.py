"""Independent source observations and timed dialogue for the active edit pipeline."""

import asyncio
from collections import Counter
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from threading import Event

from pydantic import ValidationError

from auto_clip.config import (
    BailianOptions,
    BailianVisionOptions,
    ModelProfile,
    WhisperOptions,
    resolve_profile,
)
from auto_clip.editing.output_first import EditSource, Observation
from auto_clip.jobs.budgets import BudgetExhausted
from auto_clip.media.bundle import _gather_cancel_on_error
from auto_clip.media.prepare import prepare_media
from auto_clip.media.timeline import media_cancel_scope
from auto_clip.models import DomainModel, MsInterval, PreparedAudio, PreparedMedia, Transcript
from auto_clip.providers.bailian_media import inline_media_raw_limit
from auto_clip.providers.base import CallContext, ModelRequest, ProviderError

_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
_OBSERVATION_EDGE_TOLERANCE_MS = 50
OBSERVATION_SCHEMA = {
    "type": "object",
    "required": ["observations"],
    "properties": {
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["start_ms", "end_ms", "description"],
                "properties": {
                    "start_ms": {"type": "integer", "minimum": 0},
                    "end_ms": {"type": "integer", "minimum": 1},
                    "description": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
}
_FIELD_ERRORS = {
    "missing": "is required",
    "int_type": "must be an integer",
    "string_type": "must be a string",
    "string_too_short": "must contain non-whitespace text",
    "string_too_long": "must be at most 1000 characters",
    "greater_than": "must be positive",
    "greater_than_equal": "must be nonnegative",
}


def observation_prompt(profile: ModelProfile) -> Path:
    if isinstance(profile.options, BailianVisionOptions):
        return _PROMPTS / "observe_visual_output_first.md"
    return _PROMPTS / "observe_output_first.md"


class OutputPerception(DomainModel):
    media: PreparedMedia
    observations: tuple[Observation, ...] = ()
    transcript: Transcript | None = None
    diagnostics: tuple[str, ...] = ()

    def edit_source(self, episode):
        if self.media.video_end is None or self.media.video_presentation is None:
            raise ValueError("Prepared media has no decoded video presentation")
        return EditSource(
            episode,
            self.media.timeline,
            self.media.video_end,
            self.media.video_presentation,
            self.transcript,
            self.observations,
        )


def _usable_dialogue(transcript: Transcript, presentation) -> Transcript | None:
    if any(item.severity == "error" for item in transcript.diagnostics):
        return None
    word_count = Counter(word.word_id for word in transcript.words)
    words = {word.word_id: word for word in transcript.words if word_count[word.word_id] == 1}
    retained, utterances = [], []
    used = set()
    seen_utterances = set()
    for utterance in transcript.utterances:
        if utterance.utterance_id in seen_utterances or not (
            presentation.start_ms <= utterance.start_ms < utterance.end_ms <= presentation.end_ms
        ):
            continue
        group = [words.get(word_id) for word_id in utterance.word_ids]
        if len(set(utterance.word_ids)) != len(group) or used.intersection(utterance.word_ids):
            continue
        if any(
            word is None
            or word.utterance_id != utterance.utterance_id
            or not (utterance.start_ms <= word.start_ms < word.end_ms <= utterance.end_ms)
            for word in group
        ):
            continue
        seen_utterances.add(utterance.utterance_id)
        used.update(utterance.word_ids)
        retained.extend(group)
        utterances.append(utterance)
    if not retained:
        return None
    return transcript.model_copy(
        update={
            "words": tuple(sorted(retained, key=lambda item: item.start_ms)),
            "utterances": tuple(sorted(utterances, key=lambda item: item.start_ms)),
            "trustworthy": True,
        }
    )


def _observation_contract_errors(error: ValidationError) -> list[str]:
    reasons = []
    for issue in error.errors(include_url=False, include_context=False, include_input=False):
        kind, location = issue["type"], issue["loc"]
        if kind == "model_type":
            reasons.append("observation must be an object")
        elif kind == "extra_forbidden":
            reasons.append("unexpected field")
        elif kind == "value_error" and not location:
            reasons.append("end_ms must be greater than start_ms")
        elif location and location[0] in Observation.model_fields and kind in _FIELD_ERRORS:
            reasons.append(f"{location[0]} {_FIELD_ERRORS[kind]}")
        else:
            reasons.append("invalid observation fields")
    return list(dict.fromkeys(reasons))


def _observations(raw: dict, presentation: MsInterval) -> tuple[tuple[Observation, ...], tuple[str, ...]]:
    entries = raw.get("observations") if isinstance(raw, Mapping) else None
    if not isinstance(entries, list):
        return (), ("Vision response must contain an observations array",)
    parsed = []
    rejected = []
    for index, entry in enumerate(entries):
        try:
            note = Observation.model_validate(entry)
        except ValidationError as error:
            reasons = ", ".join(_observation_contract_errors(error))
            rejected.append(f"observations[{index}]: {reasons}")
            continue
        reasons = []
        if note.start_ms < presentation.start_ms - _OBSERVATION_EDGE_TOLERANCE_MS:
            reasons.append("start_ms precedes video presentation start")
        elif note.end_ms <= presentation.start_ms:
            reasons.append("end_ms is at or before video presentation start")
        if note.start_ms >= presentation.end_ms:
            reasons.append("start_ms is at or after video presentation end")
        if note.end_ms > presentation.end_ms + _OBSERVATION_EDGE_TOLERANCE_MS:
            reasons.append("end_ms exceeds video presentation end")
        if not note.description.strip():
            reasons.append("description must contain non-whitespace text")
        if reasons:
            rejected.append(f"observations[{index}]: {', '.join(reasons)}")
            continue
        parsed.append(note.model_copy(update={
            "start_ms": max(note.start_ms, presentation.start_ms),
            "end_ms": min(note.end_ms, presentation.end_ms),
        }))
    diagnostics = (f"Discarded {len(rejected)} invalid observations", *rejected) if rejected else ()
    return tuple(sorted(parsed, key=lambda item: item.start_ms)), diagnostics


async def perceive_output_episode(
    item, policy, snapshot, registry, deadline, *, work_dir, job_id, recorder,
    prepare_slots: asyncio.Semaphore | None = None,
    vision_slots: asyncio.Semaphore | None = None,
    prepare_scope=None, analysis_deadline=None, saved_analysis=None, prepared_media=None,
    read_branch=None, write_branch=None, branch_hits=None,
):
    analysis_deadline = analysis_deadline or deadline
    asr_profile = resolve_profile(snapshot, "asr")
    early_asr = (
        isinstance(asr_profile.options, WhisperOptions) and asr_profile.options.device == "cuda"
    )
    vision_role = "episode_understanding"
    vision_profile = resolve_profile(snapshot, vision_role)
    proxy_options = {}
    if isinstance(vision_profile.options, BailianOptions):
        proxy_options = {
            "proxy_max_bytes": inline_media_raw_limit(vision_profile.options.max_inline_bytes),
            "proxy_max_long_edge": vision_profile.options.video_max_long_edge,
        }
    if isinstance(vision_profile.options, BailianVisionOptions):
        proxy_options["proxy_timecode"] = True
    loop = asyncio.get_running_loop()
    audio_ready: asyncio.Future[PreparedAudio | None] = loop.create_future()

    def publish_audio(audio: PreparedAudio | None) -> None:
        if not audio_ready.done():
            audio_ready.set_result(audio)

    def notify_from_media_thread(audio: PreparedAudio | None) -> None:
        loop.call_soon_threadsafe(publish_audio, audio)

    async def transcribe(audio, *, replaces_unverified_audio=False):
        if audio is None:
            return None, (), False
        if read_branch is not None:
            cached = await read_branch("output-asr", audio.sha256)
            if cached is not None and cached["offset_ms"] == audio.offset_ms:
                return Transcript.model_validate(cached["transcript"]), (), True
        role = "asr"
        available = (analysis_deadline - datetime.now(UTC)).total_seconds()
        if available <= 0:
            return None, ("ASR time reserved for local rendering",), False
        try:
            async with asyncio.timeout(available):
                result = await registry.resolve(asr_profile, role).transcribe(
                    audio,
                    asr_profile,
                    CallContext(
                        job_id,
                        f"{item.episode_id}:asr",
                        analysis_deadline,
                        role,
                        recorder,
                        allow_partial_asr=True,
                        replaces_unverified_audio=replaces_unverified_audio,
                    ),
                )
        except TimeoutError:
            return None, ("ASR time reserved for local rendering",), False
        except ProviderError as error:
            return None, (f"ASR {error.code}: {error}",), False
        except BudgetExhausted as error:
            return None, (str(error),), False
        return result.data, (), False

    async def observe(media: PreparedMedia):
        if media.proxy is None:
            return (), ()
        if read_branch is not None:
            cached = await read_branch("output-vision", media.proxy.sha256)
            if cached is not None:
                if branch_hits is not None:
                    branch_hits["vision"] = True
                notes = tuple(Observation.model_validate(n) for n in cached["notes"])
                return notes, tuple(cached["warnings"])
        presentation = media.video_presentation
        available = (analysis_deadline - datetime.now(UTC)).total_seconds()
        if available <= 0:
            return (), ("Vision time reserved for local rendering",)
        try:
            async with (
                asyncio.timeout(available),
                vision_slots if vision_slots is not None else nullcontext(),
            ):
                result = await registry.resolve(vision_profile, vision_role).generate(
                    ModelRequest(
                        role=vision_role,
                        prompt=observation_prompt(vision_profile).read_text(encoding="utf-8"),
                        media=(media.proxy,),
                        payload={"video_presentation": presentation.model_dump()},
                        output_schema=OBSERVATION_SCHEMA,
                        defer_item_validation="observations",
                    ),
                    vision_profile,
                    CallContext(
                        job_id, f"{item.episode_id}:understand", analysis_deadline, vision_role, recorder
                    ),
                )
        except TimeoutError:
            return (), ("Vision time reserved for local rendering",)
        except ProviderError as error:
            if error.code == "content_filtered":
                raise
            return (), (f"Vision {error.code}: {error}",)
        except BudgetExhausted as error:
            return (), (str(error),)
        notes, warnings = _observations(result.data, presentation)
        if write_branch is not None and not warnings:
            await write_branch("output-vision", media.proxy.sha256, {
                "notes": [note.model_dump(mode="json") for note in notes], "warnings": list(warnings),
            })
        return notes, warnings

    async def prepare():
        if prepared_media is not None:
            if branch_hits is not None:
                branch_hits["prepare"] = True
            publish_audio(prepared_media.audio)
            return prepared_media
        cancel = Event()
        async with prepare_slots if prepare_slots is not None else nullcontext():
            with (
                prepare_scope if prepare_scope is not None else nullcontext(),
                media_cancel_scope(cancel),
            ):
                try:
                    media = await asyncio.to_thread(
                        prepare_media,
                        item.asset.path,
                        work_dir,
                        policy,
                        deadline,
                        output_first=True,
                        max_source_duration_s=snapshot.config.execution.max_source_duration_s,
                        expected_source_hash=item.asset.sha256,
                        expected_source_size=item.asset.size_bytes,
                        on_audio_ready=notify_from_media_thread if early_asr else None,
                        **proxy_options,
                    )
                finally:
                    cancel.set()
        publish_audio(media.audio)
        stable_proxy_warnings = {
            "Video proxy preparation: Proxy did not preserve source presentation timestamps",
            "Video proxy preparation: Proxy did not preserve final frame presentation end",
        }
        if write_branch is not None and set(media.analysis_warnings) <= stable_proxy_warnings:
            await write_branch("output-media", "", media.model_dump(mode="json"))
        return media

    if saved_analysis is not None:
        media = await prepare()
        return OutputPerception.model_validate({**saved_analysis, "media": media})

    preparation = asyncio.create_task(prepare())

    async def observe_prepared():
        return await observe(await preparation)

    async def transcribe_prepared():
        audio = await audio_ready
        result = await transcribe(audio)
        verified = (await preparation).audio
        if audio == verified or (
            audio is not None and verified is not None
            and audio.model_dump(exclude={"path"}) == verified.model_dump(exclude={"path"})
        ):
            raw, warnings, hit = result
        else:
            raw, warnings, hit = await transcribe(verified, replaces_unverified_audio=audio is not None)
        if branch_hits is not None:
            branch_hits["asr"] = hit
        if raw is None:
            return None, warnings
        transcript = _usable_dialogue(raw, (await preparation).video_presentation)
        warnings = tuple(d.message for d in raw.diagnostics)
        if transcript is not None and (
            len(transcript.words) < len(raw.words) or len(transcript.utterances) < len(raw.utterances)
        ):
            warnings += ("Discarded invalid timed ASR entries",)
        if transcript is None and raw.empty_reason not in {"no_speech", "no_speech_detected"}:
            warnings += ("No usable timed ASR",)
        reusable_partial = (
            isinstance(asr_profile.options, WhisperOptions) and transcript is not None
            and all(d.code == "asr_segment_rejected" for d in raw.diagnostics)
        )
        if not hit and write_branch is not None and verified is not None and (not warnings or reusable_partial):
            await write_branch("output-asr", verified.sha256, {
                "transcript": raw.model_dump(mode="json"), "offset_ms": verified.offset_ms,
            })
        return transcript, warnings

    media, (notes, vision_warnings), (transcript, asr_warnings) = await _gather_cancel_on_error(
        preparation, asyncio.create_task(observe_prepared()), asyncio.create_task(transcribe_prepared())
    )
    return OutputPerception(
        media=media,
        observations=notes,
        transcript=transcript,
        diagnostics=media.analysis_warnings + asr_warnings + vision_warnings,
    )
