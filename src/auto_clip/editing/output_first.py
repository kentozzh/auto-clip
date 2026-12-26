"""Direct edit plans, checked against decoded source frame positions."""

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from itertools import pairwise
from math import ceil, floor
from pathlib import Path

from pydantic import ConfigDict, Field, ValidationError, field_validator, model_validator

from auto_clip.config import EditingStrategy
from auto_clip.editing.output_first_story import (
    MAX_VISUAL_STORY_ANCHOR_MS,
    STORY_ENTRY_WINDOW_MS,
    StoryContract,
    StoryLink,
    StoryProof,
    StorySpan,
    observation_id,
    story_evidence,
)
from auto_clip.media.timeline import fraction, rational
from auto_clip.models import (
    BundleRenderMap,
    BundleRenderSegment,
    DomainModel,
    Identifier,
    InputEpisode,
    MsInterval,
    Rational,
    Sha256,
    TimelineMap,
    Transcript,
    Utterance,
)
from auto_clip.providers.base import ModelRequest

TARGET_MS = 120_000
MAX_MS = 180_000
FPS = 30
MIN_SPAN_MS = (1000 + FPS - 1) // FPS
_QUIET_MARGIN_MS = 2_000
_DIALOGUE_EXTENSION_LIMIT_MS = 15_000
_DIALOGUE_CONTINUATION_GAP_MS = 3_000
_VISUAL_DETAIL_MAX_MS = 12_000
_PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "plan_output_first.md"


class Observation(MsInterval):
    description: str = Field(min_length=1, max_length=1000)


@dataclass(frozen=True)
class EditSource:
    episode: InputEpisode
    timeline: TimelineMap
    video_end: Rational
    video_presentation: MsInterval
    transcript: Transcript | None = None
    observations: tuple[Observation, ...] = ()

    @cached_property
    def frame_axis(self) -> "_FrameAxis":
        return _FrameAxis.from_source(self)

    @cached_property
    def _video_edges_ms(self) -> tuple[Fraction, Fraction]:
        stream = self.timeline.streams[0]
        start = fraction(stream.points[0].original_pts) * fraction(stream.original_time_base)
        origin = fraction(self.timeline.common_origin)
        return (start - origin) * 1000, (fraction(self.video_end) - origin) * 1000

    def edit_interval(self, interval: MsInterval) -> MsInterval | None:
        """Express outward-rounded perception endpoints on the render map's nearest-ms clock."""
        first, last = self._video_edges_ms
        if interval.start_ms < floor(first) or interval.end_ms > ceil(last):
            return None
        start = max(interval.start_ms, round(first))
        end = min(interval.end_ms, round(last))
        if start >= end:
            return None
        return MsInterval(start_ms=start, end_ms=end)


class EditPlan(DomainModel):
    candidate_id: Identifier
    bundle_hash: Sha256
    render_map: BundleRenderMap
    story: StoryProof | None = None

    @model_validator(mode="after")
    def validate_story(self) -> "EditPlan":
        if self.story is not None:
            self.story.coverage(self.render_map.segments)
        return self

    @property
    def duration_ms(self) -> int:
        return self.render_map.segments[-1].output_end_ms


class _Choice(MsInterval):
    model_config = ConfigDict(extra="ignore")

    episode_id: Identifier
    removable: bool = False
    start_utterance_id: Identifier | None = None
    end_utterance_id: Identifier | None = None

    @field_validator("removable", mode="before")
    @classmethod
    def explicit_removal_hint(cls, value):
        return value is True


class _Candidate(DomainModel):
    model_config = ConfigDict(extra="ignore")

    segments: tuple[_Choice, ...] = Field(min_length=2, max_length=8)
    story: StoryContract | None = None


class _BeatSegment(DomainModel):
    first: Identifier
    last: Identifier
    setup: Identifier | None = None


class _BeatCandidate(DomainModel):
    segments: tuple[_BeatSegment, ...] = Field(min_length=2, max_length=8)


def _speech_frames(transcript: Transcript, pts, base, origin):
    words = {word.word_id: word for word in transcript.words}
    grouped = set()
    spans = []
    for utterance in transcript.utterances:
        members = [words[key] for key in utterance.word_ids if key in words]
        if members:
            spans.append((min(word.start_ms for word in members),
                          max(word.end_ms for word in members)))
            grouped.update(word.word_id for word in members)
    spans.extend((word.start_ms, word.end_ms) for key, word in words.items() if key not in grouped)

    # Store runs of frame boundaries strictly inside speech, using exact source PTS.
    # The two ends of the available media cannot introduce a new truncation.
    runs = []
    for start, end in sorted(spans):
        left = bisect_right(pts, (origin + Fraction(start, 1000)) / base, 1)
        right = bisect_left(pts, (origin + Fraction(end, 1000)) / base, 1, len(pts) - 1)
        if left >= right:
            continue
        if runs and left <= runs[-1][1]:
            runs[-1] = (runs[-1][0], max(right, runs[-1][1]))
        else:
            runs.append((left, right))
    return tuple(runs)


@dataclass(frozen=True)
class _FrameAxis:
    source: EditSource
    base: Fraction
    pts: tuple[Fraction, ...]
    ms: tuple[int, ...]
    speech: tuple[tuple[int, int], ...]
    utterances: dict[str, Utterance]

    @classmethod
    def from_source(cls, source: EditSource):
        stream = source.timeline.streams[0]
        base = fraction(stream.original_time_base)
        origin = fraction(source.timeline.common_origin)
        pts = tuple(fraction(point.original_pts) for point in stream.points) + (
            fraction(source.video_end) / base,
        )
        transcript = source.transcript if source.transcript and source.transcript.trustworthy else None
        speech = _speech_frames(transcript, pts, base, origin) if transcript else ()
        utterances = (
            {f"{source.episode.episode_id}:{item.utterance_id}": item for item in transcript.utterances}
            if transcript else {}
        )
        return cls(
            source, base, pts, tuple(round((p * base - origin) * 1000) for p in pts),
            speech, utterances,
        )

    def speech_edges(self, frame: int) -> tuple[int, int]:
        index = bisect_right(self.speech, (frame, len(self.pts))) - 1
        if index >= 0:
            start, end = self.speech[index]
            if frame < end:
                return start - 1, end
        return frame, frame

    def use_dialogue_times(self, choice: _Choice) -> _Choice:
        start, end = choice.start_ms, choice.end_ms
        if choice.start_utterance_id is not None:
            utterance = self.utterances.get(choice.start_utterance_id)
            if utterance is None:
                raise ValueError("unknown start_utterance_id for episode")
            start = utterance.start_ms
        if choice.end_utterance_id is not None:
            utterance = self.utterances.get(choice.end_utterance_id)
            if utterance is None:
                raise ValueError("unknown end_utterance_id for episode")
            end = utterance.end_ms
        if start >= end:
            raise ValueError("dialogue-aligned interval must have start before end")
        return choice.model_copy(update={"start_ms": start, "end_ms": end})

    def evidence_cut(self, start_ms: int, end_ms: int, *, whole_segment: bool = False):
        """Project an anchor or an entire selected interval onto dialogue-safe frames."""
        presentation = self.source.video_presentation
        if whole_segment and (start_ms < presentation.start_ms or end_ms > presentation.end_ms):
            raise ValueError("interval outside decoded video")
        start = max(0, bisect_right(self.ms, start_ms) - 1)
        end = min(len(self.ms) - 1, bisect_left(self.ms, end_ms))
        if whole_segment and (start >= end or self.ms[end] - self.ms[start] < MIN_SPAN_MS):
            raise ValueError("interval is too short for one output frame")
        start, _ = self.speech_edges(start)
        _, end = self.speech_edges(end)
        return _Cut(self, start, end, False)

    def align(self, choice: _Choice):
        presentation = self.source.video_presentation
        if choice.start_ms < presentation.start_ms or choice.end_ms > presentation.end_ms:
            raise ValueError("interval outside decoded video")
        if choice.start_utterance_id is not None:
            start = max(0, bisect_right(self.ms, choice.start_ms) - 1)
        else:
            start = bisect_left(self.ms, choice.start_ms)
        if choice.end_utterance_id is not None:
            end = min(len(self.ms) - 1, bisect_left(self.ms, choice.end_ms))
        else:
            end = bisect_right(self.ms, choice.end_ms) - 1
        if not start < end or self.ms[end] - self.ms[start] < MIN_SPAN_MS:
            raise ValueError("interval is too short for one output frame")
        return _Cut(self, start, end, choice.removable)


@dataclass(frozen=True)
class _Cut:
    axis: _FrameAxis
    start: int
    end: int
    removable: bool
    keep_start: int | None = None
    keep_end: int | None = None

    @property
    def length_ms(self):
        return self.axis.ms[self.end] - self.axis.ms[self.start]

    @property
    def frames(self):
        # The renderer converts each segment to constant 30 fps before concatenation.
        return (self.length_ms * FPS + 999) // 1000

    def shorten(self, limit_ms):
        ticks = self.axis.ms
        minimum_end = bisect_left(
            ticks, ticks[self.start] + MIN_SPAN_MS, self.start + 1, self.end + 1
        )
        if self.keep_end is not None:
            minimum_end = max(minimum_end, self.keep_end)
        end = bisect_right(ticks, ticks[self.start] + limit_ms, self.start + 1, self.end + 1) - 1
        end, _ = self.axis.speech_edges(max(minimum_end, end))
        if end < minimum_end:
            _, end = self.axis.speech_edges(minimum_end)
        return replace(self, end=min(end, self.end))


class _DurationLimitError(ValueError):
    """The retained intervals exceed the encoded duration budget."""


def _protect_cuts(cuts: list[_Cut]) -> list[_Cut]:
    protected: list[_Cut] = []
    for index, cut in enumerate(cuts):
        axis = cut.axis
        previous = protected[-1] if protected else None
        following = cuts[index + 1] if index + 1 < len(cuts) else None
        lower = previous.end if previous and previous.axis is axis else 0
        upper = following.start if following and following.axis is axis else len(axis.pts) - 1
        before, after = axis.speech_edges(cut.start)
        start = before if before >= lower else after
        before, after = axis.speech_edges(cut.end)
        end = after if after <= upper else before
        if not lower <= start < end <= upper or axis.ms[end] - axis.ms[start] < MIN_SPAN_MS:
            raise ValueError(f"{axis.source.episode.episode_id}: no nonoverlapping dialogue-safe cut")
        protected.append(replace(cut, start=start, end=end))
    return protected


def _trim_quiet_margins(cuts: list[_Cut], limit_frames: int) -> None:
    margins = []
    for index, cut in enumerate(cuts):
        ticks, speech = cut.axis.ms, cut.axis.speech
        first = bisect_left(speech, (cut.start,))
        after_last = bisect_left(speech, (cut.end,))
        if first >= after_last:
            continue
        previous = cuts[index - 1] if index else None
        following = cuts[index + 1] if index + 1 < len(cuts) else None
        if not previous or previous.axis is not cut.axis or cut.start > previous.end + 2:
            speech_start = speech[first][0] - 1
            latest = min(ticks[cut.start] + _QUIET_MARGIN_MS, ticks[speech_start] - MIN_SPAN_MS)
            safe = bisect_right(ticks, latest) - 1
            if cut.keep_start is not None:
                safe = min(safe, cut.keep_start)
            margins.append((safe - cut.start, index, True, safe))
        if not following or following.axis is not cut.axis or following.start > cut.end + 2:
            near = bisect_left(ticks, ticks[cut.end] - _QUIET_MARGIN_MS)
            safe = max(near, speech[after_last - 1][1])
            if cut.keep_end is not None:
                safe = max(safe, cut.keep_end)
            margins.append((cut.end - safe, index, False, safe))

    # Share the trim across existing scene boundaries, keeping nearby dialogue intact.
    margins = sorted(margin for margin in margins if margin[0] > 0)
    for position, (_, index, at_start, safe) in enumerate(margins):
        excess = sum(cut.frames for cut in cuts) - limit_frames
        if excess <= 0:
            return
        cut = cuts[index]
        remaining = len(margins) - position
        share = (excess + remaining - 1) // remaining
        length = max(MIN_SPAN_MS, (cut.frames - share) * 1000 // FPS)
        ticks = cut.axis.ms
        if at_start:
            start = bisect_left(ticks, ticks[cut.end] - length, cut.start, cut.end)
            cuts[index] = replace(cut, start=min(start, safe))
        else:
            end = bisect_right(ticks, ticks[cut.start] + length, cut.start, cut.end + 1) - 1
            cuts[index] = replace(cut, end=max(end, safe))


def _fit(cuts: list[_Cut], cap_ms: int) -> list[_Cut]:
    limit_frames = cap_ms * FPS // 1000
    if sum(cut.frames for cut in cuts) <= limit_frames:
        return cuts
    cuts = cuts.copy()
    for cut in tuple(cuts):
        if not cut.removable or cut.keep_end is not None:
            continue
        kept = [item for item in cuts if item is not cut]
        excess = sum(item.frames for item in cuts) - limit_frames
        if (
            cut.frames <= excess
            and len({item.axis.source.episode.episode_id for item in kept}) >= 2
        ):
            cuts = kept
        if sum(item.frames for item in cuts) <= limit_frames:
            return cuts
    _trim_quiet_margins(cuts, limit_frames)
    for _ in cuts:
        excess = sum(item.frames for item in cuts) - limit_frames
        if excess <= 0:
            break
        options = []
        for index, cut in enumerate(cuts):
            trimmed = cut.shorten(max(1, cut.frames - excess) * 1000 // FPS)
            removed = cut.frames - trimmed.frames
            if not removed:
                continue
            speech = cut.axis.speech
            lost_lines = bisect_left(speech, (cut.end,)) - bisect_left(speech, (trimmed.end,))
            following = cuts[index + 1] if index + 1 < len(cuts) else None
            opens_gap = following and following.axis is cut.axis and following.start <= cut.end + 2
            score = (lost_lines, not cut.removable, bool(opens_gap),
                     removed < excess, abs(removed - excess), -cut.frames)
            options.append((score, index, trimmed))
        if not options:
            break
        _, index, cut = min(options)
        cuts[index] = cut
    if sum(item.frames for item in cuts) > limit_frames:
        frames = sum(item.frames for item in cuts)
        duration_ms = (frames * 1000 + FPS - 1) // FPS
        spans = ", ".join(
            f"{cut.axis.source.episode.episode_id}[{cut.axis.ms[cut.start]}, {cut.axis.ms[cut.end]})"
            for cut in cuts
        )
        raise _DurationLimitError(
            f"cannot fit dialogue-safe cuts within the encoded duration limit: "
            f"{duration_ms} ms after fitting, {duration_ms - cap_ms} ms over {cap_ms} ms; "
            f"protected source cuts in ms: {spans}"
        )
    return cuts


def _mapping(
    cuts: list[_Cut], candidate_id: str, bundle_hash: str, story: StoryProof | None = None,
) -> EditPlan:
    segments = []
    cursor = 0
    for cut in cuts:
        axis = cut.axis
        episode = axis.source.episode
        segments.append(
            BundleRenderSegment(
                episode_id=episode.episode_id,
                episode_index=episode.episode_index,
                source_hash=episode.asset.sha256,
                source_start_ms=axis.ms[cut.start],
                source_end_ms=axis.ms[cut.end],
                source_start_pts=rational(axis.pts[cut.start]),
                source_end_pts=rational(axis.pts[cut.end]),
                source_time_base=rational(axis.base),
                output_start_ms=cursor,
                output_end_ms=cursor + cut.length_ms,
            )
        )
        cursor += cut.length_ms
    return EditPlan(
        candidate_id=candidate_id,
        bundle_hash=bundle_hash,
        render_map=BundleRenderMap(segments=tuple(segments)),
        story=story,
    )


def _lock_story(cuts: list[_Cut], plan: EditPlan, story: StoryProof) -> list[_Cut]:
    for index, (start_ms, end_ms) in story.coverage(plan.render_map.segments).items():
        cut = cuts[index]
        cuts[index] = replace(
            cut,
            keep_start=bisect_right(cut.axis.ms, start_ms, cut.start, cut.end) - 1,
            keep_end=bisect_left(cut.axis.ms, end_ms, cut.start, cut.end + 1),
        )
    return cuts


def _include_nearby_story_evidence(cuts: list[_Cut], story: StoryProof) -> list[_Cut]:
    """Extend overlapping cuts slightly when necessary to keep a full evidence interval."""
    extended = cuts.copy()
    for role, span in story.references():
        matches = [
            index for index, cut in enumerate(cuts)
            if cut.axis.source.episode.episode_id == span.episode_id
            and cut.axis.ms[cut.start] < span.end_ms and span.start_ms < cut.axis.ms[cut.end]
        ]
        if len(matches) != 1:
            continue  # Coverage will reject evidence missing from a single selected interval.
        index = matches[0]
        original, cut = cuts[index], extended[index]
        axis = cut.axis
        ticks = axis.ms
        if ticks[cut.start] <= span.start_ms and span.end_ms <= ticks[cut.end]:
            continue
        start = min(cut.start, bisect_right(ticks, span.start_ms) - 1)
        end = max(cut.end, bisect_left(ticks, span.end_ms))
        if not 0 <= start < end < len(ticks):
            continue
        start, _ = axis.speech_edges(start)
        _, end = axis.speech_edges(end)
        added_ms = ticks[original.start] - ticks[start] + ticks[end] - ticks[original.end]
        previous = extended[index - 1] if index else None
        following = extended[index + 1] if index + 1 < len(extended) else None
        if (
            added_ms > _QUIET_MARGIN_MS
            or (previous and previous.axis is axis and start < previous.end)
            or (following and following.axis is axis and end > following.start)
        ):
            continue
        extended[index] = replace(cut, start=start, end=end)
    return extended


@dataclass(frozen=True)
class _AnchoredCut:
    cut: _Cut
    first: StorySpan
    last: StorySpan
    setup: StorySpan


def _compile_beat_candidate(candidate: _BeatCandidate, axes, evidence, candidate_id, bundle_hash):
    selected: list[_AnchoredCut] = []
    requested_intervals = []
    retained = {}

    def lookup(reference: str) -> StorySpan:
        if reference not in evidence:
            raise ValueError(f"unknown or unavailable cut evidence ID {reference[:120]!r}")
        return evidence[reference]

    for index, segment in enumerate(candidate.segments, 1):
        first, last = lookup(segment.first), lookup(segment.last)
        setup = lookup(segment.setup) if segment.setup is not None else last
        episode = first.episode_id
        if last.episode_id != episode or setup.episode_id != episode:
            raise ValueError(
                f"first, last and setup evidence of a segment must be from one episode: "
                f"segment {index} uses {segment.first!r}, {segment.last!r}, {setup.evidence_id!r}"
            )
        if last.start_ms < first.start_ms:
            raise ValueError(
                f"segment {index}: last evidence {last.evidence_id!r} at {last.start_ms} ms "
                f"precedes first evidence {first.evidence_id!r} at {first.start_ms} ms"
            )
        retained.update((span.evidence_id, span) for span in (first, last, setup))
        axis = axes[episode]
        start_ms = min(first.start_ms, setup.start_ms)
        end_ms = max(first.end_ms, last.end_ms, setup.end_ms)
        cut = axis.evidence_cut(start_ms, end_ms, whole_segment=True)
        requested_intervals.append((segment, start_ms, end_ms, cut))
        current = _AnchoredCut(cut, min((first, setup), key=lambda span: span.start_ms), last, setup)
        if selected and selected[-1].cut.axis.source.episode.episode_index > axis.source.episode.episode_index:
            raise ValueError(
                f"source episodes are out of order: segment {index} starts with {segment.first!r} "
                f"after {selected[-1].last.evidence_id!r}"
            )
        while selected and selected[-1].cut.axis is axis and cut.start <= selected[-1].cut.end:
            previous = selected[-1]
            prior = previous.cut
            if cut.end < prior.start:
                raise ValueError(f"{episode}: disjoint segments are out of source order")
            # Adjacent or overlapping edits form one continuous run of the original footage.
            entry = min((previous.first, current.first), key=lambda span: span.start_ms)
            tail = current if cut.end >= prior.end else previous
            cut = replace(cut, start=min(cut.start, prior.start), end=max(cut.end, prior.end))
            current = _AnchoredCut(cut, entry, tail.last, tail.setup)
            selected.pop()
        selected.append(current)
    if len({item.first.episode_id for item in selected}) < 2:
        used = selected[0].first.episode_id
        other = sorted({span.episode_id for span in evidence.values()} - {used})
        suggestion = (
            f"select a story-connected segment from another episode with evidence ({', '.join(other)})"
            if other else "no other episode has selectable evidence"
        )
        raise ValueError(f"at least two source episodes required; all segments use {used}; {suggestion}")
    cuts = [item.cut for item in selected]
    story = StoryProof(
        opening=selected[0].first,
        payoff=selected[-1].last,
        transitions=tuple(
            StoryLink(setup=before.setup, entry=after.first) for before, after in pairwise(selected)
        ),
        retained=tuple(retained.values()),
    )
    cuts = _lock_story(cuts, _mapping(cuts, candidate_id, bundle_hash), story)
    try:
        fitted = _fit(cuts, MAX_MS)
    except _DurationLimitError as error:
        details = []
        for index, (segment, start_ms, end_ms, cut) in enumerate(requested_intervals, 1):
            details.append(
                f"segment {index} {segment.first}..{segment.last} "
                f"(setup {segment.setup or segment.last}): [{start_ms}, {end_ms}) -> "
                f"[{cut.axis.ms[cut.start]}, {cut.axis.ms[cut.end]}) ms"
            )
        raise ValueError(f"{error}. Before merging: {'; '.join(details)}") from error
    return _mapping(fitted, candidate_id, bundle_hash, story)


def compile_edits(
    raw, sources, bundle_hash, *, max_segments, max_candidates, require_story=False,
    evidence_anchored=False, repair_options=(),
):
    """Isolate malformed candidates and rank validated edits."""
    candidates = raw.get("candidates") if isinstance(raw, Mapping) else None
    if not isinstance(candidates, list):
        return (), ("Expected an ordered list of candidates",)
    if not candidates:
        reason = "Repair review returned no approved candidates" if repair_options else "Edit planner returned no candidates"
        return (), (reason,)
    axes = {item.episode.episode_id: item.frame_axis for item in sources}
    evidence = story_evidence(sources, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS) if evidence_anchored else {}
    contract = _BeatCandidate if evidence_anchored else _Candidate
    plans, rejected = [], []
    for index, item in enumerate(candidates[:max_candidates], 1):
        if repair_options:
            if not isinstance(item, dict) or set(item) != {"repair_id"}:
                rejected.append(f"candidate {index}: repair review requires an offered repair_id")
                continue
            option = next((o for o in repair_options if o["repair_id"] == item["repair_id"]), None)
            if option is None:
                rejected.append(f"candidate {index}: unknown repair_id")
                continue
            item = {"segments": option["segments"]}
        try:
            candidate = contract.model_validate(item)
        except ValidationError as error:
            issue = error.errors(include_input=False, include_url=False)[0]
            location = ".".join(str(value) for value in issue["loc"])
            rejected.append(f"candidate {index}: invalid edit contract at {location}: {issue['msg']}")
            continue
        try:
            if len(candidate.segments) > max_segments:
                raise ValueError("too many source segments")
            candidate_id = f"candidate-{index}"
            if isinstance(candidate, _BeatCandidate):
                plans.append(_compile_beat_candidate(candidate, axes, evidence, candidate_id, bundle_hash))
                continue
            if require_story and candidate.story is None:
                raise ValueError("story contract is required")
            if len({choice.episode_id for choice in candidate.segments}) < 2:
                raise ValueError("at least two source episodes required")
            cuts = []
            previous = None
            for choice in candidate.segments:
                axis = axes.get(choice.episode_id)
                label = f"{choice.episode_id} [{choice.start_ms}, {choice.end_ms})"
                if axis is None:
                    raise ValueError(f"{label}: unknown or unavailable source")
                order = axis.source.episode.episode_index
                try:
                    choice = axis.use_dialogue_times(choice)
                    cut = axis.align(choice)
                except ValueError as error:
                    raise ValueError(f"{label}: {error}") from None
                if previous and (
                    order < previous[0]
                    or (order == previous[0] and min(choice.start_ms, axis.ms[cut.start]) < previous[1])
                ):
                    raise ValueError(f"{label}: source interval is out of order or overlaps")
                previous = (order, max(choice.end_ms, axis.ms[cut.end]))
                cuts.append(cut)
            cuts = _protect_cuts(cuts)
            story = candidate.story.resolve(sources) if candidate.story is not None else None
            if story is not None:
                cuts = _include_nearby_story_evidence(cuts, story)
                cuts = _lock_story(cuts, _mapping(cuts, candidate_id, bundle_hash), story)
            plans.append(_mapping(_fit(cuts, MAX_MS), candidate_id, bundle_hash, story))
        except (ValueError, ValidationError) as error:
            rejected.append(f"candidate {index}: {error}")
    if not repair_options:
        plans.sort(
            key=lambda plan: (
                0 if plan.duration_ms >= TARGET_MS else 1,
                0 if plan.duration_ms >= TARGET_MS else -plan.duration_ms,
            )
        )
    return tuple(plans), tuple(rejected)


def _cuts_from_plan(plan: EditPlan, sources: tuple[EditSource, ...]) -> list[_Cut]:
    axes = {source.episode.episode_id: source.frame_axis for source in sources}
    cuts = []
    for part in plan.render_map.segments:
        axis = axes[part.episode_id]
        start = bisect_left(axis.pts, fraction(part.source_start_pts))
        end = bisect_left(axis.pts, fraction(part.source_end_pts))
        cuts.append(_Cut(axis, start, end, False))
    return _lock_story(cuts, plan, plan.story) if plan.story is not None else cuts


def shorten_plan(plan: EditPlan, sources: tuple[EditSource, ...], cap_ms: int) -> EditPlan:
    cuts = _cuts_from_plan(plan, sources)
    return _mapping(_fit(_protect_cuts(cuts), cap_ms), plan.candidate_id, plan.bundle_hash, plan.story)


def extend_short_plan(plan: EditPlan, sources: tuple[EditSource, ...]) -> EditPlan:
    """Fill a small shortfall with nearby complete dialogue from the selected scenes."""
    missing = TARGET_MS - plan.duration_ms
    if not 0 < missing <= _DIALOGUE_EXTENSION_LIMIT_MS:
        return plan
    cuts = _cuts_from_plan(plan, sources)
    added = 0
    for index in reversed(range(len(cuts))):
        cut = cuts[index]
        axis = cut.axis
        following = cuts[index + 1] if index + 1 < len(cuts) else None
        limit = following.start if following and following.axis is axis else len(axis.pts) - 1
        next_line = bisect_left(axis.speech, (cut.end,))
        old_end = cut.end
        for start, end in axis.speech[next_line:]:
            if (
                end > limit
                or axis.ms[start - 1] - axis.ms[old_end] > _DIALOGUE_CONTINUATION_GAP_MS
                or added + axis.ms[end] - axis.ms[old_end] > _DIALOGUE_EXTENSION_LIMIT_MS
            ):
                break
            added += axis.ms[end] - axis.ms[old_end]
            cuts[index] = replace(cut, end=end)
            if added >= missing:
                return _mapping(cuts, plan.candidate_id, plan.bundle_hash, plan.story)
            old_end = end
    return plan


async def request_edits(
    sources, profile, backend, context, *, max_segments, max_candidates, preferred_duration_ms,
    previous_errors=(), previous_plan: EditPlan | None = None, repair_options=(),
    editing_strategy: EditingStrategy = "original",
):
    payload = {"episodes": [_planning_evidence(source) for source in sources]}
    if repair_options:
        prompt = _PROMPT.with_name("review_output_first_options.md")
        payload["repair_options"] = repair_options
        candidate_schema = {
            "type": "object", "required": ["repair_id"], "additionalProperties": False,
            "properties": {"repair_id": {"type": "string", "enum": [o["repair_id"] for o in repair_options]}},
        }
        schema_refs = {}
    else:
        prompt = _PROMPT
        payload.update(
            target_duration_ms=[TARGET_MS, MAX_MS], preferred_duration_ms=preferred_duration_ms,
            max_segments=max_segments, max_candidates=max_candidates, previous_contract_errors=previous_errors,
        )
        candidate_schema = _BeatCandidate.model_json_schema()
        schema_refs = {"$defs": candidate_schema.pop("$defs")}
        candidate_schema["properties"]["segments"]["maxItems"] = max_segments
    if previous_plan is not None:
        payload["duration_revision"] = {
            "measured_duration_ms": previous_plan.duration_ms,
            "missing_ms": TARGET_MS - previous_plan.duration_ms,
            "segments": [
                [part.episode_id, part.source_start_ms, part.source_end_ms]
                for part in previous_plan.render_map.segments
            ],
        }
    prompt_text = prompt.read_text(encoding="utf-8")
    if editing_strategy == "enhanced" and not (repair_options or previous_plan or previous_errors):
        prompt_text += "\n" + _PROMPT.with_name("edit_variant.md").read_text(encoding="utf-8")
    return await backend.generate(
        ModelRequest(
            role="edit_planning",
            prompt=prompt_text,
            media=(),
            payload=payload,
            # The transport validates the envelope. Each candidate is checked separately locally.
            output_schema={
                "type": "object",
                "required": ["candidates"],
                "properties": {"candidates": {"type": "array", "items": candidate_schema}},
                **schema_refs,
            },
            defer_item_validation="candidates",
        ),
        profile,
        context,
    )


def _planning_evidence(source: EditSource) -> dict:
    observations, scene_context = [], []
    episode_id = source.episode.episode_id
    axis = source.frame_axis
    cut_bounds = {}
    for key, anchor in story_evidence((source,), max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS).items():
        cut = axis.evidence_cut(anchor.start_ms, anchor.end_ms)
        start, end = axis.ms[cut.start], axis.ms[cut.end]
        cut_bounds[key] = [start, end, anchor.start_ms - start <= STORY_ENTRY_WINDOW_MS]
    for index, entry in enumerate(source.observations, 1):
        span = source.edit_interval(entry)
        if span is None:
            continue
        target = (
            observations if entry.end_ms - entry.start_ms <= _VISUAL_DETAIL_MAX_MS
            else scene_context
        )
        interval = {"start_ms": span.start_ms, "end_ms": span.end_ms, "description": entry.description}
        if entry.end_ms - entry.start_ms <= MAX_VISUAL_STORY_ANCHOR_MS:
            interval["evidence_id"] = observation_id(episode_id, index)
        target.append(interval)
    transcript = source.transcript
    presentation = source.edit_interval(source.video_presentation) or source.video_presentation
    return {
        "episode_id": episode_id,
        "episode_index": source.episode.episode_index,
        "cut_bounds": cut_bounds,
        "video_presentation": presentation.model_dump(),
        "observations": observations,
        "scene_context": scene_context,
        "dialogue": [
            [f"{episode_id}:{item.utterance_id}", span.start_ms, span.end_ms, item.text]
            for item in transcript.utterances
            if (span := source.edit_interval(item)) is not None
        ] if transcript and transcript.trustworthy else [],
    }
