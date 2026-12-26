"""Offline, strict configuration and immutable task snapshots. No credentials stored."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

ModelRole = Literal["asr", "episode_understanding", "arc_linking", "edit_planning", "clip_review"]
ProviderType = Literal["deepgram", "gemini", "faster_whisper", "bailian"]
VideoEncoder = Literal["libx264", "h264_nvenc"]
EditingStrategy = Literal["original", "enhanced"]
ROLES: tuple[ModelRole, ...] = (
    "asr",
    "episode_understanding",
    "arc_linking",
    "edit_planning",
    "clip_review",
)
V1_ROLES: tuple[ModelRole, ...] = ("asr", "episode_understanding", "edit_planning", "clip_review")
OUTPUT_FIRST_ROLES: tuple[ModelRole, ...] = ("asr", "episode_understanding", "edit_planning")
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
DEFAULT_MAX_SOURCE_DURATION_S = 300


class ConfigError(ValueError):
    """Safe, field-addressed preflight failure; never includes raw input values."""


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class ProviderConnection(FrozenModel):
    type: ProviderType
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    base_url: str | None = None
    request_timeout_s: PositiveInt = 120
    upload_timeout_s: PositiveInt = 120
    max_retries: Annotated[int, Field(strict=True, ge=0, le=1)] = 1
    max_concurrency: PositiveInt = 2

    @field_validator("base_url")
    @classmethod
    def valid_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            parts = urlsplit(value)
            valid = (
                parts.scheme == "https"
                and parts.hostname
                and not parts.username
                and not parts.password
                and not parts.query
                and not parts.fragment
                and not re.search(r"\s", value)
            )
            _ = parts.port
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("base_url must be HTTPS without credentials, query or fragment")
        return value.rstrip("/")

    @model_validator(mode="after")
    def default_endpoint(self) -> ProviderConnection:
        if self.type == "faster_whisper":
            if self.api_key_env is not None or self.base_url is not None:
                raise ValueError("local provider cannot have api_key_env or base_url")
            return self
        if self.api_key_env is None:
            raise ValueError("api_key_env: required for cloud provider")
        if self.type == "bailian" and self.base_url is None:
            raise ValueError("base_url: explicit Bailian region/workspace endpoint required")
        if self.base_url is None:
            endpoint = {
                "deepgram": "https://api.deepgram.com",
                "gemini": "https://generativelanguage.googleapis.com",
            }[self.type]
            object.__setattr__(self, "base_url", endpoint)
        return self


class DeepgramOptions(FrozenModel):
    language: Literal["en"] = "en"
    punctuate: bool = Field(default=True, strict=True)
    utterances: bool = Field(default=True, strict=True)
    diarize_model: Literal["v2"] = "v2"

    @field_validator("punctuate", "utterances")
    @classmethod
    def required_feature(cls, value: bool) -> bool:
        if not value:
            raise ValueError("required ASR feature cannot be disabled")
        return value


class GeminiOptions(FrozenModel):
    thinking_level: Literal["minimal", "low", "medium", "high"] = "low"
    max_output_tokens: Annotated[int, Field(strict=True, gt=0, le=65536)] = 8192
    video_fps: Annotated[float, Field(strict=True, gt=0, le=24)] = 1


class WhisperOptions(FrozenModel):
    model_path: Path
    device: Literal["cpu", "cuda"] = "cpu"
    device_index: Annotated[int, Field(strict=True, ge=0)] = 0
    compute_type: Literal["int8", "float32", "float16", "int8_float16"] = "int8"
    cpu_threads: PositiveInt = 4
    beam_size: Annotated[int, Field(strict=True, ge=1, le=10)] = 5
    language: Literal["en"] = "en"
    word_timestamps: Literal[True] = True

    @model_validator(mode="after")
    def supported_precision(self) -> WhisperOptions:
        if self.device == "cpu" and self.compute_type not in {"int8", "float32"}:
            raise ValueError("compute_type: CPU requires int8 or float32")
        return self


class BailianOptions(FrozenModel):
    # Omni JSON Mode is documented with thinking disabled, not strict JSON Schema.
    reasoning_effort: Literal["none"] = "none"
    max_output_tokens: Annotated[int, Field(strict=True, gt=0, le=32768)] = 8192
    max_inline_bytes: Annotated[int, Field(strict=True, ge=100000, le=9500000)] = 9000000
    video_max_long_edge: Annotated[int, Field(strict=True, ge=240, le=720)] = 640


class BailianVisionOptions(BailianOptions):
    max_output_tokens: Annotated[int, Field(strict=True, gt=0, le=32768)] = 2048
    video_fps: Annotated[float, Field(strict=True, ge=0.1, le=10)] = 1.0
    target_input_tokens: Annotated[int, Field(strict=True, ge=8000, le=30000)] = 24000


class ModelCapability(FrozenModel):
    provider_type: ProviderType
    roles: frozenset[ModelRole]
    thinking_levels: frozenset[str] = frozenset()
    audio_video: bool = False


# This is a reviewed allowlist, not user-declared capabilities or a live API guarantee.
MODEL_CAPABILITIES: Mapping[str, ModelCapability] = MappingProxyType(
    {
        "nova-3": ModelCapability(provider_type="deepgram", roles=frozenset({"asr"})),
        "gemini-3.8-flash": ModelCapability(
            provider_type="gemini",
            roles=frozenset(ROLES[1:]),
            thinking_levels=frozenset({"low", "medium", "high"}),
            audio_video=True,
        ),
        "gemini-3.5-flash-lite": ModelCapability(
            provider_type="gemini",
            roles=frozenset(ROLES[1:]),
            thinking_levels=frozenset({"minimal", "low", "medium", "high"}),
            audio_video=True,
        ),
        "qwen3.8-omni-flash": ModelCapability(
            provider_type="bailian", roles=frozenset(ROLES[1:]), audio_video=True,
        ),
        "qwen3.7-flash": ModelCapability(
            provider_type="bailian", roles=frozenset({"episode_understanding"}),
        ),
        **{
            name: ModelCapability(provider_type="faster_whisper", roles=frozenset({"asr"}))
            for name in ("tiny.en", "base.en", "small.en")
        },
    }
)


def _validation_message(error: ValidationError, prefix: str = "") -> str:
    # Do not print Pydantic input/ctx or YAML exception excerpts (may contain keys).
    problems = []
    for item in error.errors(include_input=False, include_context=False, include_url=False):
        location = ".".join(str(part) for part in item["loc"])
        path = ".".join(part for part in (prefix, location) if part) or "config"
        # Our custom validators use fixed messages and configuration field paths only.
        detail = item["msg"] if item["type"] == "value_error" else item["type"]
        detail = detail.removeprefix("Value error, ")
        if path != "config" and detail.startswith(("model:", "options.", "preferred_duration_ms:")):
            problems.append(f"{path}.{detail}")
        else:
            problems.append(f"{path}: {detail}")
    return "; ".join(problems)


class ModelProfile(FrozenModel):
    provider: str = Field(min_length=1)
    model: str
    options: DeepgramOptions | GeminiOptions | WhisperOptions | BailianVisionOptions | BailianOptions

    @model_validator(mode="before")
    @classmethod
    def typed_options(cls, data):
        if not isinstance(data, Mapping):
            return data
        values = dict(data)
        model = values.get("model")
        if not isinstance(model, str):
            raise ConfigError("model: explicit string identifier required")
        capability = MODEL_CAPABILITIES.get(model)
        if capability is None:
            raise ConfigError("model: unknown model; register its capabilities explicitly")
        option_type = {
            "deepgram": DeepgramOptions, "gemini": GeminiOptions,
            "faster_whisper": WhisperOptions, "bailian": BailianOptions,
        }[capability.provider_type]
        if model == "qwen3.7-flash":
            option_type = BailianVisionOptions
        try:
            options = option_type.model_validate(values.get("options", {}))
        except ValidationError as error:
            raise ConfigError(_validation_message(error, "options")) from None
        if (
            isinstance(options, GeminiOptions)
            and options.thinking_level not in capability.thinking_levels
        ):
            raise ConfigError("options.thinking_level: unsupported by selected model")
        values["options"] = options
        return values


class ExecutionConfig(FrozenModel):
    job_timeout_s: PositiveInt = 600
    max_source_duration_s: PositiveInt = DEFAULT_MAX_SOURCE_DURATION_S
    max_active_jobs: PositiveInt = 2
    max_encode_jobs: PositiveInt = 1
    max_prepare_concurrency: PositiveInt = 2

    @model_serializer(mode="wrap")
    def serialize_execution(self, serialize):
        output = serialize(self)
        # Defaults added after deployment must preserve the checksums of older snapshots.
        if self.max_source_duration_s == DEFAULT_MAX_SOURCE_DURATION_S:
            output.pop("max_source_duration_s", None)
        if self.max_prepare_concurrency == 2:
            output.pop("max_prepare_concurrency", None)
        return output


class BudgetConfig(FrozenModel):
    asr: Annotated[int, Field(strict=True, ge=1, le=1)] = 1
    understanding: Annotated[int, Field(strict=True, ge=1, le=1)] = 1
    planning: Annotated[int, Field(strict=True, ge=1, le=2)] = 2
    review: Annotated[int, Field(strict=True, ge=1, le=2)] = 2
    renders: Annotated[int, Field(strict=True, ge=1, le=2)] = 2
    recovery_rounds: Annotated[int, Field(strict=True, ge=0, le=1)] = 1


class LongformBudgetConfig(FrozenModel):
    asr: Annotated[int, Field(strict=True, ge=1, le=6)] = 6
    understanding: Annotated[int, Field(strict=True, ge=1, le=6)] = 6
    arc_linking: Annotated[int, Field(strict=True, ge=1, le=1)] = 1
    planning: Annotated[int, Field(strict=True, ge=1, le=2)] = 2
    review: Annotated[int, Field(strict=True, ge=1, le=2)] = 2
    renders: Annotated[int, Field(strict=True, ge=1, le=2)] = 2
    recovery_rounds: Annotated[int, Field(strict=True, ge=0, le=1)] = 1


class OutputConfig(FrozenModel):
    max_duration_ms: Annotated[int, Field(strict=True, gt=0, le=59000)] = 59000
    preferred_duration_ms: tuple[PositiveInt, PositiveInt] = (25000, 45000)
    max_candidates: Annotated[int, Field(strict=True, ge=1, le=3)] = 3
    max_segments: Annotated[int, Field(strict=True, ge=1, le=3)] = 3
    max_long_edge: Annotated[int, Field(strict=True, gt=0, le=1920)] = 1920
    subtitle_mode: Literal["sidecar"] = "sidecar"

    @model_validator(mode="after")
    def ordered_preference(self) -> OutputConfig:
        low, high = self.preferred_duration_ms
        if not low <= high <= self.max_duration_ms:
            raise ConfigError("preferred_duration_ms: require low <= high <= max_duration_ms")
        return self


class LongformOutputConfig(FrozenModel):
    min_duration_ms: Literal[120000] = 120000
    max_duration_ms: Annotated[int, Field(strict=True, ge=120000, le=179000)] = 179000
    preferred_duration_ms: tuple[PositiveInt, PositiveInt] = (135000, 165000)
    max_candidates: Annotated[int, Field(strict=True, ge=1, le=3)] = 3
    max_segments: Annotated[int, Field(strict=True, ge=1, le=8)] = 8
    max_long_edge: Annotated[int, Field(strict=True, gt=0, le=1920)] = 1920
    subtitle_mode: Literal["sidecar"] = "sidecar"
    video_encoder: VideoEncoder = "libx264"
    editing_strategy: EditingStrategy = "original"

    @model_serializer(mode="wrap")
    def serialize_output(self, serialize):
        output = serialize(self)
        # Omit defaults to preserve the checksums of snapshots created before these options.
        if self.video_encoder == "libx264":
            output.pop("video_encoder", None)
        if self.editing_strategy == "original":
            output.pop("editing_strategy", None)
        return output

    @model_validator(mode="after")
    def ordered_preference(self) -> LongformOutputConfig:
        low, high = self.preferred_duration_ms
        if not self.min_duration_ms <= low <= high <= self.max_duration_ms:
            raise ConfigError("preferred_duration_ms: require min <= low <= high <= max")
        return self


def validate_role(connection: ProviderConnection, profile: ModelProfile, role: ModelRole) -> None:
    capability = MODEL_CAPABILITIES.get(profile.model)
    if (
        role not in ROLES
        or capability is None
        or role not in capability.roles
        or connection.type != capability.provider_type
    ):
        raise ConfigError(f"roles.{role}: profile lacks required provider/model capabilities")


class AppConfig(FrozenModel):
    config_version: Annotated[int, Field(strict=True, ge=1, le=2)] = 1
    providers: Mapping[str, ProviderConnection] = Field(min_length=1)
    profiles: Mapping[str, ModelProfile] = Field(min_length=1)
    roles: Mapping[ModelRole, str]
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    budgets: BudgetConfig | LongformBudgetConfig = Field(default_factory=BudgetConfig)
    output: OutputConfig | LongformOutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="before")
    @classmethod
    def versioned_defaults(cls, data):
        if not isinstance(data, Mapping):
            return data
        values = dict(data)
        version = values.get("config_version", 1)
        if version == 2:
            values["output"] = LongformOutputConfig.model_validate(values.get("output", {}))
            values["budgets"] = LongformBudgetConfig.model_validate(values.get("budgets", {}))
            if "execution" not in values:
                values["execution"] = ExecutionConfig(job_timeout_s=1800)
        elif version == 1:
            values["output"] = OutputConfig.model_validate(values.get("output", {}))
            values["budgets"] = BudgetConfig.model_validate(values.get("budgets", {}))
        return values

    @model_validator(mode="after")
    def references_and_freeze(self) -> AppConfig:
        if self.config_version == 1:
            if not isinstance(self.output, OutputConfig):
                raise ConfigError("output.max_duration_ms: v1 requires single-episode limits")
            if not isinstance(self.budgets, BudgetConfig):
                raise ConfigError("budgets: v1 requires single-episode call limits")
            if "arc_linking" in self.roles:
                raise ConfigError("roles.arc_linking: requires config_version 2")
        else:
            if not isinstance(self.output, LongformOutputConfig) or not isinstance(
                self.budgets, LongformBudgetConfig
            ):
                raise ConfigError("config_version: v2 requires longform output and budgets")
        for name, profile in self.profiles.items():
            if profile.provider not in self.providers:
                raise ConfigError(f"profiles.{name}.provider: unknown connection")
            capability = MODEL_CAPABILITIES[profile.model]
            if self.providers[profile.provider].type != capability.provider_type:
                raise ConfigError(f"profiles.{name}.model: incompatible provider type")
        required = V1_ROLES if self.config_version == 1 else OUTPUT_FIRST_ROLES
        optional = tuple(role for role in ROLES if role in self.roles and role not in required)
        for role in required + optional:
            if role not in self.roles or self.roles[role] not in self.profiles:
                raise ConfigError(f"roles.{role}: missing or unknown profile")
            profile = self.profiles[self.roles[role]]
            validate_role(self.providers[profile.provider], profile, role)
        for field in ("providers", "profiles", "roles"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))
        return self

    @field_serializer("providers", "profiles", "roles")
    def serialize_mapping(self, value: Mapping):
        return dict(value)


def _config_hash(config: AppConfig) -> str:
    canonical = json.dumps(
        config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ConfigSnapshot(FrozenModel):
    config: AppConfig
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def verify_integrity(self) -> ConfigSnapshot:
        if self.sha256 != _config_hash(self.config):
            raise ConfigError("snapshot.sha256: configuration checksum mismatch")
        return self

    def with_editing_strategy(self, strategy: EditingStrategy) -> ConfigSnapshot:
        """Freeze a submission choice without changing the service's shared configuration."""
        output = self.config.output
        if not isinstance(output, LongformOutputConfig):
            if strategy == "original":
                return self
            raise ConfigError("output.editing_strategy: requires config_version 2")
        if output.editing_strategy == strategy:
            return self
        selected = LongformOutputConfig.model_validate({
            **output.model_dump(), "editing_strategy": strategy,
        })
        return freeze_config(self.config.model_copy(update={"output": selected}))


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConfigError(
                    f"YAML mapping key must be a string at line {key_node.start_mark.line + 1}"
                )
            if key in keys:
                raise ConfigError(f"duplicate YAML key at line {key_node.start_mark.line + 1}")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def load_config(path: Path, env: Mapping[str, str] | None = None) -> AppConfig:
    """Static preflight only. Check selected credentials without retaining their values."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        raise ConfigError("config: cannot read a UTF-8 configuration file") from None
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ConfigError(f"config: invalid YAML{location}") from None
    try:
        config = AppConfig.model_validate(data)
    except ValidationError as error:
        raise ConfigError(_validation_message(error)) from None
    credentials = os.environ if env is None else env
    active = V1_ROLES if config.config_version == 1 else OUTPUT_FIRST_ROLES
    selected = {config.profiles[config.roles[role]].provider for role in active}
    for name in sorted(selected):
        if config.providers[name].type == "faster_whisper":
            continue
        value = credentials.get(config.providers[name].api_key_env)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(
                f"providers.{name}.api_key_env: selected credential is missing or blank"
            )
    return config


def freeze_config(config: AppConfig) -> ConfigSnapshot:
    return ConfigSnapshot(config=config, sha256=_config_hash(config))


def resolve_profile(snapshot: ConfigSnapshot, role: ModelRole) -> ModelProfile:
    if role not in snapshot.config.roles:
        raise ConfigError(f"roles.{role}: unknown role")
    return snapshot.config.profiles[snapshot.config.roles[role]]
