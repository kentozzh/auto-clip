"""Frozen, serializable P0 domain contracts; processing belongs to later stages.

Evidence and playback intervals are integer milliseconds on the common playback
axis and are half-open [start, end). Native PTS and time bases remain rational;
they must never be reconstructed from nominal frame rates or rounded floats.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from auto_clip.config import ConfigSnapshot, ModelRole, VideoEncoder

Identifier = Annotated[str, Field(min_length=1)]
Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Integer = Annotated[int, Field(strict=True)]
NonnegativeInt = Annotated[int, Field(strict=True, ge=0)]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
Confidence = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Score = Annotated[int, Field(strict=True, ge=0, le=2)]
Verdict = Literal["pass", "fail", "uncertain"]
JobStatus = Literal[
    "queued",
    "running",
    "paused",
    "succeeded",
    "no_suitable_clip",
    "processing_failed",
    "rejected_input",
]
ErrorCode = Literal[
    "configuration_invalid",
    "input_invalid",
    "transcript_unusable",
    "provider_unavailable",
    "invalid_model_output",
    "media_failed",
    "job_deadline_exceeded",
    "render_budget_exhausted",
    "candidate_invalid",
    "narrative_uncertain",
    "no_candidate_passed",
]
QualityDimension = Literal[
    "opening_hook",
    "comprehensibility",
    "conflict_progression",
    "highlight",
    "ending_suspense",
    "continuity",
]


class DomainModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class MsInterval(DomainModel):
    """Nonempty half-open interval on the common, nonnegative playback axis."""

    start_ms: NonnegativeInt
    end_ms: PositiveInt

    @model_validator(mode="after")
    def ordered(self) -> MsInterval:
        if self.start_ms >= self.end_ms:
            raise ValueError("require start_ms < end_ms for a half-open interval")
        return self


class Rational(DomainModel):
    """Exact numerator/denominator value, including signed native media PTS."""

    numerator: Integer
    denominator: PositiveInt


class PtsInterval(DomainModel):
    start_pts: Rational
    end_pts: Rational

    @model_validator(mode="after")
    def ordered(self) -> PtsInterval:
        if (
            self.start_pts.numerator * self.end_pts.denominator
            >= self.end_pts.numerator * self.start_pts.denominator
        ):
            raise ValueError("require start_pts < end_pts for a half-open interval")
        return self


class MediaRef(DomainModel):
    """Local media reference; remote upload handles belong exclusively to adapters."""

    path: Path
    sha256: Sha256
    mime_type: Identifier
    kind: Literal["video", "audio", "image", "subtitle"]


class InputAsset(DomainModel):
    """Accepted upload metadata; construction does not imply a successful probe."""

    asset_id: Identifier
    sha256: Sha256
    path: Path
    original_name: Identifier
    size_bytes: NonnegativeInt


class MediaStream(DomainModel):
    stream_index: NonnegativeInt
    kind: Literal["video", "audio", "subtitle", "data", "attachment"]
    codec: Identifier
    time_base: Rational
    start_pts: Rational | None = None
    duration_pts: Rational | None = None
    width: PositiveInt | None = None
    height: PositiveInt | None = None
    sample_rate: PositiveInt | None = None
    channels: PositiveInt | None = None
    rotation_degrees: Integer = 0
    sample_aspect_ratio: Rational | None = None


class SourceAsset(InputAsset):
    """Probed source. Inherited path is the original; normalized_path is optional."""

    streams: tuple[MediaStream, ...] = Field(min_length=1)
    duration_ms: PositiveInt
    normalized_path: Path | None = None
    analysis_version: Identifier = "1"


class PtsMapping(DomainModel):
    original_pts: Rational
    normalized_pts: Rational


class StreamTimeline(DomainModel):
    stream_index: NonnegativeInt
    original_time_base: Rational
    normalized_time_base: Rational
    points: tuple[PtsMapping, ...] = Field(min_length=1)


class TimelineMap(DomainModel):
    """common_origin is in seconds; mapping points are ticks in their stream bases."""

    common_origin: Rational
    streams: tuple[StreamTimeline, ...] = Field(min_length=1)
    mapping_version: Identifier = "1"


class PreparedAudio(DomainModel):
    path: Path
    sha256: Sha256
    sample_rate: PositiveInt
    channels: PositiveInt
    offset_ms: Integer


class PreparedMedia(DomainModel):
    source: SourceAsset
    timeline: TimelineMap
    audio: PreparedAudio | None
    proxy: MediaRef | None
    video_presentation: MsInterval | None = None
    video_end: Rational | None = None
    analysis_warnings: tuple[str, ...] = ()


class Word(MsInterval):
    word_id: Identifier
    raw_text: Identifier
    display_text: Identifier
    confidence: Confidence
    speaker_id: Identifier | None = None
    utterance_id: Identifier | None = None


class Utterance(MsInterval):
    utterance_id: Identifier
    text: Identifier
    word_ids: tuple[Identifier, ...] = Field(min_length=1)
    speaker_id: Identifier | None = None


class TranscriptDiagnostic(DomainModel):
    code: Identifier
    message: Identifier
    severity: Literal["info", "warning", "error"]
    word_ids: tuple[Identifier, ...] = ()


class Transcript(DomainModel):
    words: tuple[Word, ...] = ()
    utterances: tuple[Utterance, ...] = ()
    speaker_ids: tuple[Identifier, ...] = ()
    empty_reason: Identifier | None = None
    trustworthy: bool = False
    diagnostics: tuple[TranscriptDiagnostic, ...] = ()

    @model_validator(mode="after")
    def explicit_empty_result(self) -> Transcript:
        if not self.words and self.empty_reason is None:
            raise ValueError("empty_reason is required for an empty transcript")
        if self.words and self.empty_reason is not None:
            raise ValueError("empty_reason is only valid for an empty transcript")
        return self


class Shot(MsInterval):
    shot_id: Identifier
    pts: PtsInterval
    representative_frame_id: Identifier | None = None


class SpeechRegion(MsInterval):
    region_id: Identifier
    confidence: Confidence | None = None


class Keyframe(DomainModel):
    frame_id: Identifier
    time_ms: NonnegativeInt
    pts: Rational
    media: MediaRef


class BoundaryEvidence(DomainModel):
    shots: tuple[Shot, ...] = ()
    speech_regions: tuple[SpeechRegion, ...] = ()
    keyframes: tuple[Keyframe, ...] = ()


class EvidenceLocation(MsInterval):
    evidence_id: Identifier
    kind: Literal["word", "utterance", "shot", "keyframe", "event", "rendered_clip"]


class CharacterUnknown(DomainModel):
    character_id: Identifier
    description: Identifier
    unknown_fields: tuple[Identifier, ...] = ()


class EpisodeEvent(MsInterval):
    event_id: Identifier
    facts: tuple[Identifier, ...] = Field(min_length=1)
    evidence: tuple[EvidenceLocation, ...] = Field(min_length=1)
    action: Identifier | None = None
    change: Identifier | None = None
    event_types: tuple[Identifier, ...] = ()
    goal: Identifier | None = None
    obstacle: Identifier | None = None
    dialogue_claims: tuple[Identifier, ...] = ()
    dialogue_grounding: Literal["none", "supported", "conflicted", "unverified"] = "none"
    conflicted_dialogue_claims: tuple[Identifier, ...] = ()
    opening_hook: bool = False
    highlight: bool = False
    unresolved_question: Identifier | None = None
    prerequisite_event_ids: tuple[Identifier, ...] = ()
    character_ids: tuple[Identifier, ...] = ()
    relationships: tuple[Identifier, ...] = ()
    goals: tuple[Identifier, ...] = ()
    uncertain: tuple[Identifier, ...] = ()


class EpisodeEvents(DomainModel):
    events: tuple[EpisodeEvent, ...] = ()
    characters: tuple[CharacterUnknown, ...] = ()
    subtitle_presence: Literal["present", "absent", "uncertain"]
    source_hash: Sha256 | None = None
    uncertain: tuple[Identifier, ...] = ()


class EpisodeEvidence(DomainModel):
    source_hash: Sha256
    source_duration_ms: PositiveInt | None = None
    timeline: TimelineMap
    transcript: Transcript
    boundaries: BoundaryEvidence
    events: EpisodeEvents


class QualityScores(DomainModel):
    opening_hook: Score
    comprehensibility: Score
    conflict_progression: Score
    highlight: Score
    ending_suspense: Score
    continuity: Score


class QualityEvidence(DomainModel):
    dimension: QualityDimension
    explanation: Identifier
    locations: tuple[EvidenceLocation, ...] = ()
    uncertain: bool = False


class QualityAssessment(DomainModel):
    scores: QualityScores
    evidence: tuple[QualityEvidence, ...] = ()


class ClipPolicy(DomainModel):
    max_duration_ms: Annotated[int, Field(strict=True, gt=0, le=59000)] = 59000
    preferred_duration_ms: tuple[PositiveInt, PositiveInt] = (25000, 45000)
    max_candidates: Annotated[int, Field(strict=True, ge=1, le=3)] = 3
    max_segments: Annotated[int, Field(strict=True, ge=1, le=3)] = 3
    max_long_edge: Annotated[int, Field(strict=True, gt=0, le=1920)] = 1920
    preserve_aspect_ratio: Literal[True] = True
    allow_upscale: Literal[False] = False
    subtitle_mode: Literal["sidecar"] = "sidecar"
    minimum_scores: QualityScores = Field(
        default_factory=lambda: QualityScores(
            opening_hook=1,
            comprehensibility=2,
            conflict_progression=1,
            highlight=1,
            ending_suspense=1,
            continuity=1,
        )
    )
    require_complete_dialogue: Literal[True] = True
    require_technical_pass: Literal[True] = True
    reject_key_uncertainty: Literal[True] = True

    @field_validator("minimum_scores")
    @classmethod
    def cannot_weaken_quality_gate(cls, scores: QualityScores) -> QualityScores:
        for dimension, value in scores.model_dump().items():
            minimum = 2 if dimension == "comprehensibility" else 1
            if value < minimum:
                raise ValueError(f"minimum_scores.{dimension} must be at least {minimum}")
        return scores

    @model_validator(mode="after")
    def ordered_preference(self) -> ClipPolicy:
        low, high = self.preferred_duration_ms
        if not low <= high <= self.max_duration_ms:
            raise ValueError("preferred_duration_ms requires low <= high <= max_duration_ms")
        return self


class SourceSegment(MsInterval):
    source_hash: Sha256
    evidence_ids: tuple[Identifier, ...] = Field(min_length=1)


class ClipCandidate(DomainModel):
    candidate_id: Identifier
    source_hash: Sha256
    segments: tuple[SourceSegment, ...] = Field(min_length=1, max_length=3)
    quality: QualityAssessment
    rank: PositiveInt
    ranking_reason: Identifier
    risks: tuple[Identifier, ...] = ()
    version: PositiveInt = 1


class CandidateBatch(DomainModel):
    candidates: tuple[ClipCandidate, ...] = Field(default=(), max_length=3)
    rejected: tuple[CandidateRejection, ...] = Field(default=(), max_length=3)
    empty_reason: Identifier | None = None


class RenderSegment(DomainModel):
    source_start_ms: NonnegativeInt
    source_end_ms: PositiveInt
    output_start_ms: NonnegativeInt
    output_end_ms: PositiveInt

    @model_validator(mode="after")
    def unaltered_duration(self) -> RenderSegment:
        source_duration = self.source_end_ms - self.source_start_ms
        output_duration = self.output_end_ms - self.output_start_ms
        if source_duration <= 0 or output_duration <= 0:
            raise ValueError("source and output intervals must be nonempty and ordered")
        if source_duration != output_duration:
            raise ValueError("render mapping must preserve source duration")
        return self


class RenderMap(DomainModel):
    segments: tuple[RenderSegment, ...] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def continuous_output_and_ordered_source(self) -> RenderMap:
        next_output_start = 0
        previous_source_end = 0
        for segment in self.segments:
            if segment.output_start_ms != next_output_start:
                raise ValueError("render output must begin at zero and have no gaps or overlaps")
            if segment.source_start_ms < previous_source_end:
                raise ValueError("render source intervals must be ordered without overlap")
            next_output_start = segment.output_end_ms
            previous_source_end = segment.source_end_ms
        return self


class ValidatedPlan(DomainModel):
    candidate_id: Identifier
    source_hash: Sha256
    segments: tuple[SourceSegment, ...] = Field(min_length=1, max_length=3)
    render_map: RenderMap
    version: PositiveInt = 1

    @model_validator(mode="after")
    def consistent_source_mapping(self) -> ValidatedPlan:
        if len(self.segments) != len(self.render_map.segments):
            raise ValueError("render mapping must describe every retained segment")
        for retained, mapped in zip(self.segments, self.render_map.segments, strict=True):
            if retained.source_hash != self.source_hash:
                raise ValueError("retained segment source_hash differs from the plan source_hash")
            if (retained.start_ms, retained.end_ms) != (
                mapped.source_start_ms,
                mapped.source_end_ms,
            ):
                raise ValueError("render mapping differs from the retained source interval")
        return self


class Problem(DomainModel):
    code: ErrorCode
    stage: Identifier
    message: Identifier
    interval: MsInterval | None = None
    evidence_ids: tuple[Identifier, ...] = ()
    category: (
        Literal[
            "boundary",
            "missing_context",
            "unclear_reference",
            "discontinuity",
            "narrative_direction",
            "technical",
            "uncertainty",
        ]
        | None
    ) = None


class CandidateRejection(DomainModel):
    candidate_id: Identifier
    reasons: tuple[Problem, ...] = Field(min_length=1)


class ValidationBatch(DomainModel):
    valid: tuple[ValidatedPlan, ...] = Field(default=(), max_length=3)
    rejected: tuple[CandidateRejection, ...] = Field(default=(), max_length=3)


class RenderedClip(DomainModel):
    candidate_id: Identifier
    source_hash: Sha256
    media: MediaRef
    render_map: RenderMap
    duration_ms: PositiveInt
    subtitle: MediaRef | None = None
    render_attempt: Annotated[int, Field(strict=True, ge=1, le=2)]


class TechnicalCheck(DomainModel):
    name: Identifier
    verdict: Verdict
    detail: Identifier


class TechnicalReport(DomainModel):
    verdict: Verdict
    checks: tuple[TechnicalCheck, ...]
    video_presentation: MsInterval
    audio_presentation: MsInterval | None = None
    defects: tuple[Problem, ...] = ()


class QualityReport(DomainModel):
    verdict: Verdict
    quality: QualityAssessment
    dialogue_complete: Verdict
    defects: tuple[Problem, ...] = ()


class RepairInstruction(DomainModel):
    candidate_id: Identifier
    defects: tuple[Problem, ...] = Field(min_length=1)
    allowed_source_ranges: tuple[SourceSegment, ...] = Field(min_length=1)
    version: PositiveInt
    base_candidate: ClipCandidate
    editable_segment_indices: tuple[NonnegativeInt, ...] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def bound_to_base_candidate(self) -> RepairInstruction:
        if self.base_candidate.candidate_id != self.candidate_id:
            raise ValueError("repair candidate_id must match base_candidate")
        if self.version != self.base_candidate.version + 1:
            raise ValueError("repair version must follow base_candidate version")
        if len(set(self.editable_segment_indices)) != len(self.editable_segment_indices):
            raise ValueError("editable_segment_indices must be unique")
        if any(
            index >= len(self.base_candidate.segments) for index in self.editable_segment_indices
        ):
            raise ValueError("editable_segment_indices out of range")
        if any(
            segment.source_hash != self.base_candidate.source_hash
            for segment in (*self.base_candidate.segments, *self.allowed_source_ranges)
        ):
            raise ValueError("repair source_hash must match base_candidate")
        return self


class RecoveryAction(DomainModel):
    """A single selected recovery branch; this model does not select that branch."""

    action: Literal["next_candidate", "repair", "stop"]
    reason: Identifier
    candidate_id: Identifier | None = None
    repair: RepairInstruction | None = None

    @model_validator(mode="after")
    def one_branch_payload(self) -> RecoveryAction:
        if self.action == "next_candidate":
            valid = self.candidate_id is not None and self.repair is None
        elif self.action == "repair":
            valid = self.repair is not None and self.candidate_id is None
        else:
            valid = self.candidate_id is None and self.repair is None
        if not valid:
            raise ValueError("recovery action requires exactly its selected branch payload")
        return self


class RecoveryBudget(DomainModel):
    remaining_planning_calls: Annotated[int, Field(strict=True, ge=0, le=2)]
    remaining_review_calls: Annotated[int, Field(strict=True, ge=0, le=2)]
    remaining_renders: Annotated[int, Field(strict=True, ge=0, le=2)]
    remaining_recovery_rounds: Annotated[int, Field(strict=True, ge=0, le=1)]


class ManifestFile(DomainModel):
    name: Literal["clip.mp4", "clip.srt", "manifest.json"]
    path: Path
    sha256: Sha256
    mime_type: Identifier
    size_bytes: NonnegativeInt


class StageStatistic(DomainModel):
    stage: Identifier
    elapsed_ms: NonnegativeInt
    cache_hit: bool = False


class ModelCallStatistic(DomainModel):
    role: ModelRole
    logical_call_id: Identifier
    transport_attempts: NonnegativeInt
    configured_model: Identifier
    reported_model_version: Identifier = "unknown"
    input_tokens: NonnegativeInt | None = None
    output_tokens: NonnegativeInt | None = None


class ProcessingStatistics(DomainModel):
    queue_wait_ms: NonnegativeInt = 0
    elapsed_ms: NonnegativeInt = 0
    stages: tuple[StageStatistic, ...] = ()
    calls: tuple[ModelCallStatistic, ...] = ()
    render_attempts: NonnegativeInt = 0
    recovery_rounds: NonnegativeInt = 0


class JobManifest(DomainModel):
    job_id: Identifier
    status: JobStatus
    source_hash: Sha256
    clip_hash: Sha256 | None = None
    config_snapshot: ConfigSnapshot
    files: tuple[ManifestFile, ...] = ()
    actual_duration_ms: PositiveInt | None = None
    statistics: ProcessingStatistics = Field(default_factory=ProcessingStatistics)
    reasons: tuple[Problem, ...] = ()
    schema_version: Identifier = "1"


class JobResult(DomainModel):
    job_id: Identifier
    status: JobStatus
    manifest: JobManifest | None = None
    reasons: tuple[Problem, ...] = ()

    @model_validator(mode="after")
    def consistent_manifest(self) -> JobResult:
        if self.manifest is not None and (self.manifest.job_id, self.manifest.status) != (
            self.job_id,
            self.status,
        ):
            raise ValueError("manifest job_id and status must match the job result")
        return self


# Version 2 bundle contracts are separate from the persisted single-episode
# contracts above. Historical v1 JSON must not acquire a new interpretation.
class InputEpisode(DomainModel):
    episode_id: Identifier
    episode_index: NonnegativeInt
    asset: InputAsset


MAX_SERIES_EPISODES = 200


class InputSeries(DomainModel):
    episodes: tuple[InputEpisode, ...] = Field(min_length=2, max_length=MAX_SERIES_EPISODES)
    bundle_hash: Sha256 | None = None

    @model_validator(mode="after")
    def ordered_unique_sources(self) -> InputSeries:
        indices = [item.episode_index for item in self.episodes]
        ids = [item.episode_id for item in self.episodes]
        hashes = [item.asset.sha256 for item in self.episodes]
        if indices != list(range(indices[0], indices[0] + len(indices))):
            raise ValueError("episode_index must be consecutive and ordered")
        if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
            raise ValueError("episode IDs and source hashes must be unique")
        if any(item.asset.size_bytes > 500_000_000 for item in self.episodes):
            raise ValueError("episode exceeds 500,000,000 bytes")
        canonical = json.dumps(
            [(item.episode_index, item.episode_id, item.asset.sha256) for item in self.episodes],
            separators=(",", ":"),
        )
        calculated = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if self.bundle_hash is not None and self.bundle_hash != calculated:
            raise ValueError("bundle_hash does not match ordered sources")
        object.__setattr__(self, "bundle_hash", calculated)
        return self


class InputBundle(InputSeries):
    episodes: tuple[InputEpisode, ...] = Field(min_length=2, max_length=6)

    @model_validator(mode="after")
    def limit_bundle_size(self) -> InputBundle:
        if sum(item.asset.size_bytes for item in self.episodes) > 2_000_000_000:
            raise ValueError("bundle exceeds 2,000,000,000 bytes")
        return self


class EpisodeEvidenceItem(DomainModel):
    episode: InputEpisode
    evidence: EpisodeEvidence

    @model_validator(mode="after")
    def same_source(self) -> EpisodeEvidenceItem:
        if self.episode.asset.sha256 != self.evidence.source_hash:
            raise ValueError("episode evidence source hash differs from input")
        return self


class BundleEvidence(DomainModel):
    bundle: InputBundle
    items: tuple[EpisodeEvidenceItem, ...]

    @model_validator(mode="after")
    def complete_ordered_bundle(self) -> BundleEvidence:
        if tuple(item.episode for item in self.items) != self.bundle.episodes:
            raise ValueError("bundle evidence must contain every episode in order")
        return self


class BundleEvidenceLocation(MsInterval):
    episode_id: Identifier
    source_hash: Sha256
    evidence_id: Identifier
    kind: Literal["word", "utterance", "shot", "keyframe", "event"]


class BundleQualityEvidence(DomainModel):
    dimension: QualityDimension
    explanation: Identifier
    locations: tuple[BundleEvidenceLocation, ...] = ()
    uncertain: bool = False


class BundleQualityAssessment(DomainModel):
    scores: QualityScores
    evidence: tuple[BundleQualityEvidence, ...] = ()


class BundleProblem(DomainModel):
    code: ErrorCode
    stage: Identifier
    message: Identifier
    time_axis: Literal["source", "output", "none"] = "none"
    interval: MsInterval | None = None
    episode_id: Identifier | None = None
    source_hash: Sha256 | None = None
    evidence_ids: tuple[Identifier, ...] = ()
    category: Identifier | None = None

    @model_validator(mode="after")
    def scoped_interval(self) -> BundleProblem:
        if (
            self.time_axis == "source"
            and self.interval is not None
            and (self.episode_id is None or self.source_hash is None)
        ):
            raise ValueError("source interval requires episode_id and source_hash")
        if self.time_axis != "source" and (
            self.episode_id is not None or self.source_hash is not None
        ):
            raise ValueError("source identity requires source time_axis")
        return self


class StoryAnchor(DomainModel):
    episode_id: Identifier
    source_hash: Sha256
    event_id: Identifier


class StoryCharacterRef(DomainModel):
    episode_id: Identifier
    source_hash: Sha256
    character_id: Identifier


class StoryEventLink(DomainModel):
    kind: Literal["prerequisite", "payoff"]
    from_event: StoryAnchor
    to_event: StoryAnchor
    evidence: tuple[BundleEvidenceLocation, ...] = Field(min_length=1)
    uncertain: bool = False


class StoryCharacterLink(DomainModel):
    from_character: StoryCharacterRef
    to_character: StoryCharacterRef
    evidence: tuple[BundleEvidenceLocation, ...] = Field(min_length=1)
    uncertain: bool = False


class StoryArc(DomainModel):
    arc_id: Identifier
    event_refs: tuple[StoryAnchor, ...] = Field(min_length=2)
    opening_event: StoryAnchor
    highlight_event: StoryAnchor
    ending_event: StoryAnchor
    unresolved_question: Identifier

    @model_validator(mode="after")
    def anchors_belong_to_arc(self) -> StoryArc:
        if any(
            item not in self.event_refs
            for item in (self.opening_event, self.highlight_event, self.ending_event)
        ):
            raise ValueError("opening, highlight and ending must belong to arc")
        return self


class StoryGraph(DomainModel):
    bundle_hash: Sha256
    event_links: tuple[StoryEventLink, ...] = ()
    character_links: tuple[StoryCharacterLink, ...] = ()
    arcs: tuple[StoryArc, ...] = Field(default=(), max_length=3)
    uncertain: tuple[Identifier, ...] = ()


class BundleClipPolicy(DomainModel):
    min_duration_ms: Literal[120000] = 120000
    max_duration_ms: Annotated[int, Field(strict=True, ge=120000, le=179000)] = 179000
    hard_max_duration_ms: Literal[180000] = 180000
    preferred_duration_ms: tuple[PositiveInt, PositiveInt] = (135000, 165000)
    max_candidates: Annotated[int, Field(strict=True, ge=1, le=3)] = 3
    max_segments: Annotated[int, Field(strict=True, ge=1, le=8)] = 8
    max_long_edge: Annotated[int, Field(strict=True, gt=0, le=1920)] = 1920
    subtitle_mode: Literal["sidecar"] = "sidecar"
    video_encoder: VideoEncoder = Field(default="libx264", exclude=True)
    minimum_scores: QualityScores = Field(default_factory=lambda: ClipPolicy().minimum_scores)

    @field_validator("minimum_scores")
    @classmethod
    def cannot_weaken_quality_gate(cls, scores: QualityScores) -> QualityScores:
        for dimension, value in scores.model_dump().items():
            minimum = 2 if dimension == "comprehensibility" else 1
            if value < minimum:
                raise ValueError(f"minimum_scores.{dimension} must be at least {minimum}")
        return scores

    @model_validator(mode="after")
    def ordered_preference(self) -> BundleClipPolicy:
        low, high = self.preferred_duration_ms
        if not self.min_duration_ms <= low <= high <= self.max_duration_ms:
            raise ValueError("preferred_duration_ms must fit inside longform planning bounds")
        return self


class BundleSourceSegment(MsInterval):
    episode_id: Identifier
    source_hash: Sha256
    evidence_ids: tuple[Identifier, ...] = Field(min_length=1)


class BundleClipCandidate(DomainModel):
    candidate_id: Identifier
    arc_id: Identifier
    bundle_hash: Sha256
    segments: tuple[BundleSourceSegment, ...] = Field(min_length=2, max_length=8)
    quality: BundleQualityAssessment
    rank: PositiveInt
    ranking_reason: Identifier
    risks: tuple[Identifier, ...] = ()
    version: PositiveInt = 1


class BundleCandidateBatch(DomainModel):
    candidates: tuple[BundleClipCandidate, ...] = Field(default=(), max_length=3)
    rejected: tuple[BundleCandidateRejection, ...] = Field(default=(), max_length=3)
    empty_reason: Identifier | None = None


class BundleCandidateRejection(DomainModel):
    candidate_id: Identifier
    reasons: tuple[BundleProblem, ...] = Field(min_length=1)


class BundleRepairInstruction(DomainModel):
    candidate_id: Identifier
    bundle_hash: Sha256
    defects: tuple[BundleProblem, ...] = Field(min_length=1)
    allowed_source_ranges: tuple[BundleSourceSegment, ...] = Field(min_length=1)
    version: PositiveInt
    base_candidate: BundleClipCandidate
    editable_segment_indices: tuple[NonnegativeInt, ...] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def bound_to_candidate(self) -> BundleRepairInstruction:
        if (self.candidate_id, self.bundle_hash) != (
            self.base_candidate.candidate_id,
            self.base_candidate.bundle_hash,
        ) or self.version != self.base_candidate.version + 1:
            raise ValueError("repair must bind base candidate, bundle and next version")
        if len(set(self.editable_segment_indices)) != len(self.editable_segment_indices) or any(
            index >= len(self.base_candidate.segments) for index in self.editable_segment_indices
        ):
            raise ValueError("editable_segment_indices must be unique and within candidate")
        editable_sources = {
            (
                self.base_candidate.segments[index].episode_id,
                self.base_candidate.segments[index].source_hash,
            )
            for index in self.editable_segment_indices
        }
        if any(
            (item.episode_id, item.source_hash) not in editable_sources
            for item in self.allowed_source_ranges
        ):
            raise ValueError("allowed repair source must belong to an editable episode")
        return self


class BundleRenderSegment(DomainModel):
    episode_id: Identifier
    episode_index: NonnegativeInt
    source_hash: Sha256
    source_start_ms: NonnegativeInt
    source_end_ms: PositiveInt
    source_start_pts: Rational
    source_end_pts: Rational
    source_time_base: Rational
    output_start_ms: NonnegativeInt
    output_end_ms: PositiveInt

    @model_validator(mode="after")
    def unaltered_duration(self) -> BundleRenderSegment:
        source_length = self.source_end_ms - self.source_start_ms
        if source_length <= 0 or source_length != self.output_end_ms - self.output_start_ms:
            raise ValueError("render segment must preserve positive source duration")
        if (
            self.source_start_pts.numerator * self.source_end_pts.denominator
            >= self.source_end_pts.numerator * self.source_start_pts.denominator
        ):
            raise ValueError("source PTS must increase")
        time_base = Fraction(self.source_time_base.numerator, self.source_time_base.denominator)
        if time_base <= 0:
            raise ValueError("source time base must be positive")
        pts_duration_ms = (
            (
                Fraction(self.source_end_pts.numerator, self.source_end_pts.denominator)
                - Fraction(self.source_start_pts.numerator, self.source_start_pts.denominator)
            )
            * time_base
            * 1000
        )
        if abs(pts_duration_ms - source_length) > 2:
            raise ValueError("source PTS duration differs from mapped milliseconds")
        return self


class BundleRenderMap(DomainModel):
    segments: tuple[BundleRenderSegment, ...] = Field(min_length=2, max_length=8)

    @model_validator(mode="after")
    def chronological_continuous(self) -> BundleRenderMap:
        output_end = 0
        previous: BundleRenderSegment | None = None
        for segment in self.segments:
            if segment.output_start_ms != output_end:
                raise ValueError("render output must begin at zero and be continuous")
            if previous is not None and (
                segment.episode_index < previous.episode_index
                or (
                    segment.episode_index == previous.episode_index
                    and (
                        segment.episode_id != previous.episode_id
                        or segment.source_hash != previous.source_hash
                        or segment.source_start_ms < previous.source_end_ms
                    )
                )
            ):
                raise ValueError("render sources must be in episode and local order")
            output_end = segment.output_end_ms
            previous = segment
        return self


class BundleValidatedPlan(DomainModel):
    candidate_id: Identifier
    bundle_hash: Sha256
    segments: tuple[BundleSourceSegment, ...] = Field(min_length=2, max_length=8)
    render_map: BundleRenderMap
    version: PositiveInt = 1

    @model_validator(mode="after")
    def matches_mapping(self) -> BundleValidatedPlan:
        if len(self.segments) != len(self.render_map.segments):
            raise ValueError("render mapping must describe each retained segment")
        for source, mapped in zip(self.segments, self.render_map.segments, strict=True):
            if (source.episode_id, source.source_hash, source.start_ms, source.end_ms) != (
                mapped.episode_id,
                mapped.source_hash,
                mapped.source_start_ms,
                mapped.source_end_ms,
            ):
                raise ValueError("render mapping differs from retained source")
        return self


class BundleValidationBatch(DomainModel):
    valid: tuple[BundleValidatedPlan, ...] = Field(default=(), max_length=3)
    rejected: tuple[BundleCandidateRejection, ...] = Field(default=(), max_length=3)


class BundleRenderedClip(DomainModel):
    candidate_id: Identifier
    bundle_hash: Sha256
    media: MediaRef
    render_map: BundleRenderMap
    duration_ms: PositiveInt
    subtitle: MediaRef | None = None
    render_attempt: Annotated[int, Field(strict=True, ge=1, le=2)]
    video_encoder: VideoEncoder = "libx264"


class BundleReviewEvidence(DomainModel):
    """What an unprimed viewer can locate on the rendered output timeline."""

    dimension: QualityDimension
    explanation: Identifier
    output_intervals: tuple[MsInterval, ...] = ()
    uncertain: bool = False


class BundleReviewChecks(DomainModel):
    dialogue_complete: Verdict
    context_complete: Verdict
    cross_episode_continuity: Verdict
    story_progression: Verdict
    highlight_present: Verdict
    ending_unresolved: Verdict


class BundleQualityReport(DomainModel):
    candidate_id: Identifier
    bundle_hash: Sha256
    verdict: Verdict
    scores: QualityScores
    evidence: tuple[BundleReviewEvidence, ...]
    checks: BundleReviewChecks
    defects: tuple[BundleProblem, ...] = ()


class BundleRecoveryOptions(DomainModel):
    clip: BundleRenderedClip
    current_candidate: BundleClipCandidate
    alternatives: tuple[BundleClipCandidate, ...] = ()
    allowed_source_ranges: tuple[BundleSourceSegment, ...] = ()

    @model_validator(mode="after")
    def same_bundle_and_candidate(self) -> BundleRecoveryOptions:
        if (
            self.clip.bundle_hash != self.current_candidate.bundle_hash
            or self.clip.candidate_id != self.current_candidate.candidate_id
            or len(self.clip.render_map.segments) != len(self.current_candidate.segments)
        ):
            raise ValueError("recovery clip and current candidate must match bundle and segments")
        for mapped, segment in zip(
            self.clip.render_map.segments, self.current_candidate.segments, strict=True
        ):
            if (
                mapped.episode_id != segment.episode_id
                or mapped.source_hash != segment.source_hash
                or mapped.source_start_ms != segment.start_ms
                or mapped.source_end_ms != segment.end_ms
            ):
                raise ValueError("recovery clip mapping differs from candidate")
        if any(
            candidate.bundle_hash != self.clip.bundle_hash
            or candidate.candidate_id == self.clip.candidate_id
            for candidate in self.alternatives
        ) or len({candidate.candidate_id for candidate in self.alternatives}) != len(
            self.alternatives
        ):
            raise ValueError("recovery alternatives must be distinct candidates of the same bundle")
        selected = {
            (segment.episode_id, segment.source_hash) for segment in self.current_candidate.segments
        }
        if any(
            (segment.episode_id, segment.source_hash) not in selected
            for segment in self.allowed_source_ranges
        ):
            raise ValueError("repair range must stay in a selected episode")
        return self


class BundleRecoveryAction(DomainModel):
    action: Literal["next_candidate", "repair", "stop"]
    reason: Identifier
    candidate_id: Identifier | None = None
    repair: BundleRepairInstruction | None = None
    terminal_status: Literal["no_suitable_clip"] | None = None

    @model_validator(mode="after")
    def one_branch(self) -> BundleRecoveryAction:
        valid = (
            (
                self.action == "repair"
                and self.repair is not None
                and self.candidate_id is None
                and self.terminal_status is None
            )
            or (
                self.action == "next_candidate"
                and self.candidate_id is not None
                and self.repair is None
                and self.terminal_status is None
            )
            or (
                self.action == "stop"
                and self.candidate_id is None
                and self.repair is None
                and self.terminal_status == "no_suitable_clip"
            )
        )
        if not valid:
            raise ValueError("recovery action must select exactly one branch")
        return self


class BundleJobManifest(DomainModel):
    job_id: Identifier
    status: JobStatus
    bundle_hash: Sha256
    source_episodes: tuple[InputEpisode, ...] = Field(min_length=2, max_length=6)
    used_episode_ids: tuple[Identifier, ...] | None = None
    clip_hash: Sha256 | None = None
    config_snapshot: ConfigSnapshot
    files: tuple[ManifestFile, ...] = ()
    actual_duration_ms: PositiveInt | None = None
    video_encoder: VideoEncoder | None = None
    delivery_mode: Literal["local_fallback"] | None = None
    statistics: ProcessingStatistics = Field(default_factory=ProcessingStatistics)
    reasons: tuple[Problem, ...] = ()
    schema_version: Literal["2"] = "2"

    @model_validator(mode="after")
    def consistent_sources(self) -> BundleJobManifest:
        if InputBundle(episodes=self.source_episodes).bundle_hash != self.bundle_hash:
            raise ValueError("manifest source episodes differ from bundle_hash")
        return self
