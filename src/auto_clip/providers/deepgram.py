"""Native, single-attempt Deepgram prerecorded ASR and strict normalization."""

from __future__ import annotations

import asyncio
import hashlib
import math
import mimetypes
import re
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from itertools import pairwise
from typing import Any

from auto_clip.config import (
    ConfigError,
    DeepgramOptions,
    ModelProfile,
    ProviderConnection,
    validate_role,
)
from auto_clip.models import PreparedAudio, Transcript, TranscriptDiagnostic, Utterance, Word
from auto_clip.providers.base import CallContext, CallResult, ProviderError, Usage
from auto_clip.providers.http import ProviderHTTP


def _number(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError("Expected numeric ASR value")
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Expected finite ASR value")
    return number


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty ASR text")
    return value


def _speaker(value: Any) -> str:
    if type(value) is not int or value < 0:
        raise ValueError("Expected anonymous speaker number")
    return f"speaker-{value}"


def _interval(raw: dict, offset_ms: int) -> tuple[int, int]:
    start, end = _number(raw["start"]), _number(raw["end"])
    if start < 0 or start >= end:
        raise ValueError("Invalid ASR time interval")
    start_ms = int((start * 1000).to_integral_value(rounding=ROUND_FLOOR)) + offset_ms
    end_ms = int((end * 1000).to_integral_value(rounding=ROUND_CEILING)) + offset_ms
    if start_ms < 0 or start_ms >= end_ms:
        raise ValueError("ASR interval lies outside the common playback axis")
    return start_ms, end_ms


def _word_key(raw: dict) -> tuple:
    return (
        _number(raw["start"]),
        _number(raw["end"]),
        _text(raw["word"]),
        _speaker(raw["speaker"]),
    )


def _word(raw: dict, index: int, offset_ms: int) -> Word:
    start_ms, end_ms = _interval(raw, offset_ms)
    confidence = _number(raw["confidence"])
    if not 0 <= confidence <= 1:
        raise ValueError("Invalid ASR confidence")
    raw_text = _text(raw["word"])
    return Word(
        word_id=f"w{index:06d}",
        raw_text=raw_text,
        display_text=_text(raw.get("punctuated_word", raw_text)),
        start_ms=start_ms,
        end_ms=end_ms,
        confidence=float(confidence),
        speaker_id=_speaker(raw["speaker"]),
    )


def _lexemes(text: str) -> tuple[str, ...]:
    # Ignore presentation punctuation/case, while preserving word boundaries
    # and contractions. In particular, "20No" must not match "20 No".
    return tuple(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.casefold().replace("’", "'")))


def _validate_text(text: str, words: list[Word]) -> None:
    tokens = _lexemes(_text(text))
    positions = {0}
    for word in words:
        # The service explicitly supplies the raw/display correspondence; do
        # not infer number conversions or accept arbitrary replacement text.
        variants = {_lexemes(word.raw_text), _lexemes(word.display_text)}
        positions = {
            position + len(variant)
            for position in positions
            for variant in variants
            if variant and tokens[position : position + len(variant)] == variant
        }
        if not positions:
            raise ValueError("Transcript text differs from its timed words")
    if len(tokens) not in positions:
        raise ValueError("Transcript text contains untimed words")


def _normalize(payload: dict, offset_ms: int) -> Transcript:
    results = payload["results"]
    channels = results["channels"]
    # Requests do not enable multichannel; silently discarding a channel would
    # discard dialogue and violate the protected-word contract.
    if not isinstance(channels, list) or len(channels) != 1:
        raise ValueError("Expected one mixed transcription channel")
    alternative = channels[0]["alternatives"][0]
    raw_words = alternative["words"]
    transcript_text = alternative["transcript"]
    if not isinstance(raw_words, list) or not isinstance(transcript_text, str):
        raise TypeError("Invalid transcription shape")
    if not raw_words:
        if transcript_text.strip() or results.get("utterances"):
            raise ValueError("Transcript text has no protected word timing")
        return Transcript(empty_reason="no_speech_detected")
    _text(transcript_text)

    words = [_word(raw, index, offset_ms) for index, raw in enumerate(raw_words, start=1)]
    _validate_text(transcript_text, words)
    keys = [_word_key(raw) for raw in raw_words]
    if any(current[0] < previous[0] for previous, current in pairwise(keys)):
        raise ValueError("Words are not chronologically ordered")
    lookup = {key: index for index, key in enumerate(keys)}
    if len(lookup) != len(keys):
        raise ValueError("Ambiguous duplicate word timing")
    raw_utterances = results["utterances"]
    if not isinstance(raw_utterances, list) or not raw_utterances:
        raise ValueError("Missing utterance boundaries")
    assigned: set[int] = set()
    utterances = []
    previous_start = Decimal(-1)
    for index, raw in enumerate(raw_utterances, start=1):
        start_ms, end_ms = _interval(raw, offset_ms)
        start = _number(raw["start"])
        if start < previous_start:
            raise ValueError("Utterances are not chronologically ordered")
        previous_start = start
        if type(raw["channel"]) is not int or raw["channel"] != 0:
            raise ValueError("Unexpected utterance channel")
        speaker_id = _speaker(raw["speaker"])
        utterance_id = f"u{index:06d}"
        if not isinstance(raw["words"], list) or not raw["words"]:
            raise ValueError("Utterance has no word references")
        word_indices = [lookup[_word_key(word)] for word in raw["words"]]
        if word_indices != sorted(word_indices):
            raise ValueError("Utterance words are not ordered")
        _validate_text(raw["transcript"], [words[i] for i in word_indices])
        for word_index in word_indices:
            word = words[word_index]
            if (
                word_index in assigned
                or word.speaker_id != speaker_id
                or word.start_ms < start_ms
                or word.end_ms > end_ms
            ):
                raise ValueError("Inconsistent utterance word references")
            assigned.add(word_index)
            words[word_index] = word.model_copy(update={"utterance_id": utterance_id})
        utterances.append(
            Utterance(
                utterance_id=utterance_id,
                text=_text(raw["transcript"]),
                start_ms=start_ms,
                end_ms=end_ms,
                speaker_id=speaker_id,
                word_ids=tuple(words[i].word_id for i in word_indices),
            )
        )
    if len(assigned) != len(words):
        raise ValueError("Some words lack utterance protection")
    # Different speakers may overlap. Never trim either protected interval.
    # Trustworthiness remains false until the evidence stage reconciles ASR
    # against actual speech activity and video evidence.
    return Transcript(
        words=tuple(words),
        utterances=tuple(utterances),
        speaker_ids=tuple(dict.fromkeys(word.speaker_id for word in words)),
    )


def _usable_utterances(payload: dict, offset_ms: int) -> Transcript:
    results = payload["results"]
    channels = results["channels"]
    if len(channels) != 1:
        raise ValueError("Expected one mixed transcription channel")
    primary = channels[0]["alternatives"][0]["words"]
    lookup = {}
    for index, raw in enumerate(primary):
        try:
            key = _word_key(raw)
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        # A duplicate source word cannot be identified unambiguously.
        lookup[key] = None if key in lookup else index
    words, utterances, used = [], [], set()
    for raw in results["utterances"]:
        try:
            indices = [lookup[_word_key(word)] for word in raw["words"]]
            if None in indices or len(set(indices)) != len(indices) or used.intersection(indices):
                continue
            parsed = _normalize({"results": {
                "channels": [{"alternatives": [{"transcript": raw["transcript"],
                                                 "words": [primary[i] for i in indices]}]}],
                "utterances": [raw],
            }}, offset_ms)
            utterance, = parsed.utterances
            if utterances and utterance.start_ms < utterances[-1].start_ms:
                continue
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            continue
        utterance_id = f"u{len(utterances) + 1:06d}"
        group = tuple(word.model_copy(update={
            "word_id": f"w{i:06d}", "utterance_id": utterance_id,
        }) for i, word in enumerate(parsed.words, len(words) + 1))
        words.extend(group)
        used.update(indices)
        utterances.append(utterance.model_copy(update={
            "utterance_id": utterance_id, "word_ids": tuple(word.word_id for word in group),
        }))
    return Transcript(
        words=tuple(sorted(words, key=lambda word: word.start_ms)), utterances=tuple(utterances),
        speaker_ids=tuple(dict.fromkeys(word.speaker_id for word in words)),
        diagnostics=(TranscriptDiagnostic(code="asr_segment_rejected", severity="warning",
                     message="Discarded incomplete or invalid ASR rows"),),
        empty_reason=None if words else "no_usable_timed_speech",
    )


def _safe_label(value: Any, credential: str) -> str | None:
    if (
        isinstance(value, str)
        and value.strip()
        and len(value) <= 256
        and value.isprintable()
        and credential not in value
    ):
        return value
    return None


def _metadata(payload: dict, credential: str) -> tuple[str | None, str, Usage]:
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        return None, "unknown", Usage()
    request_id = _safe_label(metadata.get("request_id"), credential)
    versions = []
    models, model_info = metadata.get("models"), metadata.get("model_info")
    if isinstance(models, list) and isinstance(model_info, dict):
        for model in models:
            info = model_info.get(model) if isinstance(model, str) else None
            version = (
                _safe_label(info.get("version"), credential) if isinstance(info, dict) else None
            )
            if version and version not in versions:
                versions.append(version)
    duration = metadata.get("duration")
    audio_seconds = None
    if isinstance(duration, (int, float, Decimal)) and not isinstance(duration, bool):
        converted = float(duration)
        if math.isfinite(converted) and converted >= 0:
            audio_seconds = converted
    return request_id, ", ".join(versions) or "unknown", Usage(audio_seconds=audio_seconds)


class DeepgramBackend:
    def __init__(self, connection: ProviderConnection, *, http: ProviderHTTP | None = None):
        if connection.type != "deepgram":
            raise ConfigError("Deepgram backend requires a Deepgram connection")
        if http is not None and http.connection != connection:
            raise ConfigError("Injected HTTP connection differs from selected ASR connection")
        self.connection = connection
        self.http = http or ProviderHTTP(connection)

    async def transcribe(
        self,
        audio: PreparedAudio,
        profile: ModelProfile,
        context: CallContext,
    ) -> CallResult[Transcript]:
        validate_role(self.connection, profile, context.role)
        if not isinstance(profile.options, DeepgramOptions):
            raise ConfigError("ASR profile requires Deepgram options")
        self.http.remaining(context)
        credential = self.http.credential(context)

        def read_verified_audio():
            try:
                data = audio.path.read_bytes()
            except OSError:
                return None
            return data if hashlib.sha256(data).hexdigest() == audio.sha256 else None

        content = None
        read_expired = False
        try:
            content = await asyncio.wait_for(
                asyncio.to_thread(read_verified_audio), timeout=self.http.remaining(context)
            )
        except TimeoutError:
            read_expired = True
        if read_expired:
            raise ProviderError(
                "Task deadline exceeded while reading prepared audio",
                code="job_deadline_exceeded",
                stage=context.role,
            )
        self.http.remaining(context)
        if content is None:
            raise ProviderError(
                "Prepared audio is unavailable or its checksum has changed",
                code="input_invalid",
                stage=context.role,
            )
        mime_type = (
            "audio/wav"
            if audio.path.suffix.lower() == ".wav"
            else mimetypes.guess_type(audio.path.name)[0] or "application/octet-stream"
        )
        response = await self.http.request(
            "POST",
            f"{self.connection.base_url}/v1/listen",
            context,
            phase="transcribe",
            read_usage=lambda payload: _metadata(payload, credential)[2],
            headers={"Authorization": f"Token {credential}", "Content-Type": mime_type},
            params={"model": profile.model, **profile.options.model_dump()},
            content=content,
        )
        result = None
        try:
            # Decimal parsing avoids e.g. 0.29 * 1000 gaining a spurious ms.
            payload = response.json(parse_float=Decimal)
            try:
                transcript = _normalize(payload, audio.offset_ms)
            except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError):
                if not context.allow_partial_asr:
                    raise
                transcript = _usable_utterances(payload, audio.offset_ms)
            request_id, model_version, usage = _metadata(payload, credential)
            result = CallResult[Transcript](
                data=transcript,
                configured_model=profile.model,
                reported_model_version=model_version,
                request_id=request_id,
                usage=usage,
            )
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError):
            pass
        # Raise outside the handler so raw response/JSON validation exceptions
        # cannot remain attached as __context__ and leak through traceback logs.
        if result is None:
            raise ProviderError(
                "Deepgram returned an unusable timed transcript",
                code="invalid_model_output",
                stage=context.role,
            )
        return result
