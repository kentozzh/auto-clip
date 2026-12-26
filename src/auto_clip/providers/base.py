"""Vendor-neutral async contracts; adapters alone own SDK clients and credentials."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Generic, Literal, Protocol, TypeVar

from pydantic import AwareDatetime, Field

from auto_clip.config import FrozenModel, ModelProfile, ModelRole
from auto_clip.models import MediaRef, PreparedAudio, Transcript

T = TypeVar("T")


class ModelRequest(FrozenModel):
    # Deliberately no previous messages/history/session id. Review starts fresh.
    role: ModelRole
    prompt: str = Field(min_length=1)
    media: tuple[MediaRef, ...] = ()
    payload: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    # Keep the full schema in the model request. The caller checks members
    # of this array individually so one bad member need not discard the rest.
    defer_item_validation: str | None = None


class Usage(FrozenModel):
    input_tokens: int | None = Field(default=None, ge=0, strict=True)
    output_tokens: int | None = Field(default=None, ge=0, strict=True)
    audio_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cached_input_tokens: int | None = Field(default=None, ge=0, strict=True)
    reasoning_tokens: int | None = Field(default=None, ge=0, strict=True)


def reported_count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


class CallEvent(FrozenModel):
    logical_call_id: str
    attempt_no: int = Field(ge=1, strict=True)
    event_type: Literal["started", "succeeded", "failed", "retry_scheduled"]
    at: AwareDatetime
    request_id: str | None = None
    usage: Usage = Field(default_factory=Usage)
    error_code: str | None = None
    provider_error_message: str | None = None
    phase: Literal["upload", "processing", "generate", "cleanup", "transcribe"] | None = None
    elapsed_ms: int | None = Field(default=None, ge=0, strict=True)


class CallRecorder(Protocol):
    async def record(self, event: CallEvent) -> None: ...


class Clock(Protocol):
    def utc_now(self) -> datetime: ...

    async def sleep(self, seconds: float) -> None: ...


@dataclass(frozen=True)
class CallContext:
    job_id: str
    logical_call_id: str
    deadline_at: datetime
    role: ModelRole
    recorder: CallRecorder
    attempt_no: int = 1
    allow_partial_asr: bool = False
    replaces_unverified_audio: bool = False

    def __post_init__(self) -> None:
        if self.deadline_at.tzinfo is None or self.deadline_at.utcoffset() is None:
            raise ValueError("deadline_at must include a timezone")
        if type(self.attempt_no) is not int or self.attempt_no < 1:
            raise ValueError("attempt_no must be a positive integer")


class CallResult(FrozenModel, Generic[T]):
    data: T
    configured_model: str
    reported_model_version: str = "unknown"
    request_id: str | None = None
    usage: Usage = Field(default_factory=Usage)


class ProviderError(RuntimeError):
    """Normalized failure; adapters must supply sanitized messages, never raw responses."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_unavailable",
        stage: ModelRole,
        retryable: bool = False,
        request_id: str | None = None,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        provider_error_message: str | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.retryable = retryable
        self.request_id = request_id
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.provider_error_message = provider_error_message


class ASRBackend(Protocol):
    async def transcribe(
        self, audio: PreparedAudio, profile: ModelProfile, context: CallContext
    ) -> CallResult[Transcript]: ...


class MultimodalBackend(Protocol):
    async def generate(
        self, request: ModelRequest, profile: ModelProfile, context: CallContext
    ) -> CallResult[dict]: ...
