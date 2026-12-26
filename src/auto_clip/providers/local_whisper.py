"""Deadline-bound local ASR with reusable, killable native inference children."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import sys
import time
import wave
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from auto_clip.config import ModelProfile, ProviderConnection, WhisperOptions, validate_role
from auto_clip.models import PreparedAudio, Transcript, TranscriptDiagnostic, Utterance, Word
from auto_clip.providers.base import CallContext, CallEvent, CallResult, ProviderError, Usage
from auto_clip.providers.local_model import model_fingerprint


def _number(value) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Invalid ASR number")
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Invalid ASR number")
    return result


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.casefold().replace("’", "'"))


def _normalize_segment(segment, duration, offset_ms, word_offset, utterance_id, previous):
    text = segment["text"].strip()
    timed = segment["words"]
    if not timed or not text:
        raise ValueError("Text has no timed words")
    duration_ms = int((duration * 1000).to_integral_value(rounding=ROUND_CEILING))
    group = []
    for item in timed:
        start, end, probability = (_number(item[name]) for name in ("start", "end", "probability"))
        word = item["word"].strip()
        if not word or start < 0 or start < previous or start > end or end > duration:
            raise ValueError("Invalid local word timing")
        if not 0 <= probability <= 1:
            raise ValueError("Invalid local word probability")
        previous = start
        start_ms = int((start * 1000).to_integral_value(rounding=ROUND_FLOOR))
        end_ms = int((end * 1000).to_integral_value(rounding=ROUND_CEILING))
        if start_ms == end_ms:
            # A point on a millisecond boundary needs one tick for cut protection.
            if end_ms == duration_ms:
                start_ms -= 1
            else:
                end_ms += 1
        group.append(Word(
            word_id=f"w{word_offset + len(group) + 1:06d}",
            raw_text=word, display_text=word, start_ms=start_ms + offset_ms,
            end_ms=end_ms + offset_ms, confidence=float(probability), utterance_id=utterance_id,
        ))
    if _tokens(text) != [token for word in group for token in _tokens(word.display_text)]:
        raise ValueError("ASR text differs from its timed words")
    utterance = Utterance(
        utterance_id=utterance_id, text=text, start_ms=min(word.start_ms for word in group),
        end_ms=max(word.end_ms for word in group), word_ids=tuple(word.word_id for word in group),
    )
    return group, utterance, previous


def normalize_transcript(raw: dict, *, offset_ms: int, allow_partial: bool = False) -> Transcript:
    duration = _number(raw["duration"])
    if duration <= 0 or not isinstance(raw["segments"], list):
        raise ValueError("Invalid audio duration or segments")
    words, utterances = [], []
    previous = Decimal(-1)
    rejected = 0
    for segment in raw["segments"]:
        utterance_id = f"u{len(utterances) + 1:06d}"
        try:
            if not segment["text"].strip() and not segment["words"]:
                continue
            group, utterance, previous = _normalize_segment(
                segment, duration, offset_ms, len(words), utterance_id, previous
            )
        except (TypeError, ValueError, KeyError, AttributeError):
            if not allow_partial:
                raise
            rejected += 1
        else:
            words.extend(group)
            utterances.append(utterance)
    diagnostics = (TranscriptDiagnostic(
        code="asr_segment_rejected", message=f"Discarded {rejected} invalid ASR segments",
        severity="warning",
    ),) if rejected else ()
    return Transcript(
        words=tuple(words), utterances=tuple(utterances), diagnostics=diagnostics,
        empty_reason=None if words else "no_usable_timed_speech" if rejected else "no_speech_detected",
    )


class WhisperProcess:
    def __init__(self, *, command: list[str] | None = None):
        self.command = command or [sys.executable, "-u", "-m", "auto_clip.providers.whisper_worker"]
        self.process: asyncio.subprocess.Process | None = None

    async def transcribe(self, payload: dict) -> dict:
        try:
            if self.process is None or self.process.returncode is not None:
                self.process = await asyncio.create_subprocess_exec(
                    *self.command,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    limit=16 * 1024 * 1024,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            self.process.stdin.write(json.dumps(payload).encode() + b"\n")
            await self.process.stdin.drain()
            line = await self.process.stdout.readline()
            if not line:
                raise ValueError("Inference process exited")
            return json.loads(line)
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        process, self.process = self.process, None
        if process is not None:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await process.wait()


def _audio_duration(audio: PreparedAudio) -> float:
    if hashlib.sha256(audio.path.read_bytes()).hexdigest() != audio.sha256:
        raise ValueError("Audio checksum mismatch")
    with wave.open(str(audio.path), "rb") as stream:
        if stream.getframerate() != 16000 or stream.getnchannels() != 1:
            raise ValueError("Expected 16 kHz mono WAV")
        return stream.getnframes() / stream.getframerate()


class LocalWhisperBackend:
    def __init__(
        self, connection: ProviderConnection, *, worker_factory: Callable = WhisperProcess
    ):
        self.connection = connection
        self._workers = [worker_factory() for _ in range(connection.max_concurrency)]
        self._available = asyncio.Queue()
        for worker in self._workers:
            self._available.put_nowait(worker)

    async def aclose(self) -> None:
        await asyncio.gather(*(worker.aclose() for worker in self._workers))

    async def transcribe(
        self, audio: PreparedAudio, profile: ModelProfile, context: CallContext
    ) -> CallResult[Transcript]:
        validate_role(self.connection, profile, context.role)
        if context.role != "asr" or not isinstance(profile.options, WhisperOptions):
            raise ProviderError(
                "Invalid local ASR profile", code="configuration_invalid", stage=context.role
            )
        start = time.monotonic()
        remaining = (context.deadline_at - datetime.now(UTC)).total_seconds()
        budget = min(remaining, self.connection.request_timeout_s)
        worker, result, error = None, None, None
        try:
            async with asyncio.timeout(max(0, budget)):
                await self._event(context, "started", start)
                worker = await self._available.get()
                try:
                    duration = await asyncio.to_thread(_audio_duration, audio)
                except (OSError, ValueError, wave.Error):
                    raise ProviderError(
                        "Prepared audio is unavailable or has changed",
                        code="input_invalid",
                        stage="asr",
                    ) from None
                fingerprint = await asyncio.to_thread(model_fingerprint, profile.options.model_path)
                raw = await worker.transcribe(
                    {
                        "options": profile.options.model_dump(mode="json"),
                        "audio_path": str(audio.path.resolve()),
                        "fingerprint": fingerprint,
                    }
                )
                if not isinstance(raw, dict) or raw.get("error"):
                    raise ProviderError(
                        "Local ASR inference failed; check model and CPU/CUDA setup",
                        code="provider_unavailable",
                        stage="asr",
                    )
                if abs(raw["duration"] - duration) > 0.05:
                    raise ValueError("ASR audio duration mismatch")
                transcript = normalize_transcript(
                    raw, offset_ms=audio.offset_ms, allow_partial=context.allow_partial_asr
                )
                result = CallResult[Transcript](
                    data=transcript,
                    configured_model=profile.model,
                    reported_model_version=fingerprint,
                    usage=Usage(audio_seconds=duration),
                )
                await self._event(context, "succeeded", start, usage=result.usage)
        except TimeoutError:
            error = ProviderError(
                "Local ASR deadline exceeded",
                code="job_deadline_exceeded" if remaining <= budget else "provider_unavailable",
                stage="asr",
            )
        except ProviderError as caught:
            error = caught
        except asyncio.CancelledError:
            if worker is not None:
                await worker.aclose()
            raise
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
            error = ProviderError(
                "Local ASR returned an unusable timed transcript",
                code="invalid_model_output",
                stage="asr",
            )
        finally:
            if worker is not None:
                if result is None:
                    await worker.aclose()
                self._available.put_nowait(worker)
        if error is not None:
            # Recording must not extend an expired task indefinitely.
            try:
                async with asyncio.timeout(0.1):
                    await self._event(context, "failed", start, error)
            except TimeoutError:
                pass
            raise error
        return result

    async def _event(self, context, kind, start, error=None, *, usage=None):
        await context.recorder.record(
            CallEvent(
                logical_call_id=context.logical_call_id,
                attempt_no=context.attempt_no,
                event_type=kind,
                phase="transcribe",
                at=datetime.now(UTC),
                elapsed_ms=int((time.monotonic() - start) * 1000),
                error_code=error.code if error else None,
                usage=usage if usage is not None else Usage(),
            )
        )
