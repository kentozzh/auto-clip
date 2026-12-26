"""Local enhanced plans, frame alignment and validated checkpoint readers for up to 12 runs."""

from dataclasses import replace
from itertools import product

from pydantic import Field, model_validator

from auto_clip.editing.output_first import FPS, MAX_MS, EditPlan, _cuts_from_plan, _mapping
from auto_clip.editing.output_first_story import (
    MAX_VISUAL_STORY_ANCHOR_MS,
    StoryLink,
    StoryProof,
    StorySpan,
    story_evidence,
)
from auto_clip.enhanced.contracts import Decision
from auto_clip.media.timeline import fraction
from auto_clip.models import BundleRenderedClip, BundleRenderMap, BundleRenderSegment


class _WideMap(BundleRenderMap):
    segments: tuple[BundleRenderSegment, ...] = Field(min_length=9, max_length=12)

    @model_validator(mode="after")
    def verify_sources(self):
        # The ordinary map already checks output continuity and source ordering.
        # A wide checkpoint must also identify the same asset and clock whenever
        # an episode is revisited, including across the two mapping batches.
        origins, indexes = {}, {}
        frames = 0
        for part in self.segments:
            ep = part.episode_id
            base = fraction(part.source_time_base)
            key = part.episode_index, part.source_hash, base
            start = fraction(part.source_start_pts) * base * 1000 - part.source_start_ms
            end = fraction(part.source_end_pts) * base * 1000 - part.source_end_ms
            identity, origin = origins.setdefault(ep, (key, start))
            if (identity != key or indexes.setdefault(part.episode_index, ep) != ep
                    or max(abs(start - origin), abs(end - origin)) > 2):
                raise ValueError("Inconsistent source identity or clock")
            frames += ((part.output_end_ms - part.output_start_ms) * FPS + 999) // 1000
        if len(origins) < 2 or frames > MAX_MS * FPS // 1000:
            raise ValueError("Wide edit requires multiple episodes and a valid frame budget")
        return self


class _WideProof(StoryProof):
    transitions: tuple[StoryLink, ...] = Field(max_length=11)
    retained: tuple[StorySpan, ...] = Field(default=(), max_length=36)


def mapping(cuts, candidate_id, bundle_hash, story=None) -> EditPlan:
    """Use the original source PTS mapping, including for transitions after smoothing."""
    if not 2 <= len(cuts) <= 12 or sum(c.frames for c in cuts) > MAX_MS * FPS // 1000:
        raise ValueError("Segment count or rounded frame budget exceeded")
    if len(cuts) <= 8:
        return _mapping(cuts, candidate_id, bundle_hash, story)
    # Both batches have at least two segments. Check their shared seam again
    # using the inherited cross-segment validators on the combined mapping.
    left = _mapping(cuts[:6], candidate_id, bundle_hash)
    right = _mapping(cuts[6:], candidate_id, bundle_hash)
    offset = left.duration_ms
    shifted = tuple(s.model_copy(update={
        "output_start_ms": s.output_start_ms + offset,
        "output_end_ms": s.output_end_ms + offset,
    }) for s in right.render_map.segments)
    return EditPlan(
        candidate_id=candidate_id, bundle_hash=bundle_hash,
        render_map=_WideMap(segments=left.render_map.segments + shifted), story=story,
    )


def compile_wide(anchors, sources, bundle_hash, policy, name, *, handles=None) -> EditPlan | None:
    """Compile only ordered, non-overlapping evidence runs without fitting away material."""
    if not 2 <= len(anchors) <= policy.max_segments <= 12:
        return None
    axes = {s.episode.episode_id: s.frame_axis for s in sources}
    evidence = story_evidence(sources, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS)
    cuts, entries, setups, retained = [], [], [], {}
    try:
        for anchor in anchors:
            first, last = evidence[anchor.first], evidence[anchor.last]
            setup = evidence[anchor.setup] if anchor.setup is not None else last
            if (first.episode_id != last.episode_id or first.episode_id != setup.episode_id
                    or first.start_ms > last.start_ms):
                return None
            entry = min((first, setup), key=lambda ref: ref.start_ms)
            stop = max(first.end_ms, last.end_ms, setup.end_ms)
            axis = axes[first.episode_id]
            cut = axis.evidence_cut(entry.start_ms, stop, whole_segment=True)
            if handles:
                # Word-level pauses can be inside a coarse ASR line. Apply validated
                # handles before bounding total frames, never through a wider policy.
                for side, field in (("entry", "start"), ("exit", "end")):
                    handle = handles.get((len(cuts), side))
                    if handle:
                        if handle["sha256"] != axis.source.episode.asset.sha256:
                            return None
                        cut = replace(cut, **{field: axis.ms.index(handle["edge_ms"])})
                if axis.ms[cut.start] > entry.start_ms or axis.ms[cut.end] < stop:
                    return None
            cuts.append(cut)
            entries.append(entry)
            setups.append(setup)
            retained.update((ref.evidence_id, ref) for ref in (first, last, setup))
        if len({ref.episode_id for ref in entries}) < 2:
            return None
        if sum(c.frames for c in cuts) > policy.hard_max_duration_ms * FPS // 1000:
            return None
        proof = _WideProof if len(cuts) > 8 else StoryProof
        story = proof(
            opening=entries[0], payoff=evidence[anchors[-1].last],
            transitions=tuple(StoryLink(setup=setup, entry=entry)
                              for setup, entry in zip(setups[:-1], entries[1:], strict=True)),
            retained=tuple(retained.values()),
        )
        return mapping(cuts, name, bundle_hash, story)
    except (KeyError, IndexError, ValueError):
        return None


def sync_handles(raw, polished, sources, transitions):
    """Keep the 30 fps concatenation near the audio clock using only verified handles."""
    raw_cuts = _cuts_from_plan(raw, sources)
    cuts = _cuts_from_plan(polished, sources)
    joins = {j["after_segment"]: j for j in transitions.get("joins", ())}
    # Each state tracks cumulative frame rounding error in 1/(fps*1000) s.
    states = {0: (0, ())}
    for i, (base, held) in enumerate(zip(raw_cuts, cuts, strict=True)):
        choices = {}
        left, right = joins.get(i), joins.get(i + 1)
        for a, b in product(range(3), repeat=2):
            if held.start + a > base.start or held.end - b < base.end:
                continue
            cut = replace(held, start=held.start + a, end=held.end - b)
            before = cut.axis.ms[cut.start] - cut.axis.ms[held.start]
            after = cut.axis.ms[held.end] - cut.axis.ms[cut.end]
            if before and (not left or left.get("voice_in") or left.get("beat") == "address_entry"
                           or before * 2 > left["after_ms"] - 120):
                continue
            if after and (not right or right.get("motion_release") or right.get("voice_out")
                          or after * 2 > right["after_ms"] - 120):
                continue
            if cut.length_ms < min(3000, held.length_ms):
                continue
            # fps=30 rounds each input run separately to its nearest frame.
            ticks = cut.length_ms * FPS
            delta = ((ticks + 500) // 1000) * 1000 - ticks
            for drift, (cost, history) in states.items():
                shift = drift + delta
                loss = cost + (shift / FPS) ** 2 + 2 * (before + after)
                if shift not in choices or loss < choices[shift][0]:
                    choices[shift] = (loss, (*history, (cut, before, after, shift)))
        states = choices
    _, sequence = min(states.values(), key=lambda s: s[0])
    revised = mapping([row[0] for row in sequence], polished.candidate_id, polished.bundle_hash, polished.story)
    for i, (_, before, after, _) in enumerate(sequence):
        for amount, position, key in ((before, i, "incoming_ms"), (after, i + 1, "outgoing_ms")):
            if amount:
                joins[position][key] -= amount
                joins[position]["after_ms"] -= amount
    transitions["sync"] = [{"incoming_reduction_ms": a, "outgoing_reduction_ms": b,
                            "predicted_video_offset_ms": round(d / FPS, 3)} for _, a, b, d in sequence]
    transitions["final_ms"] = revised.duration_ms
    return revised


def _object(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("Missing checkpoint object")
    return value


def load_render_map(data) -> BundleRenderMap:
    """Only opt into the wider schema when the stored edit actually exceeds eight runs."""
    parts = _object(data).get("segments")
    if not isinstance(parts, (list, tuple)) or not 2 <= len(parts) <= 12:
        raise ValueError("Expected two to twelve render segments")
    schema = _WideMap if len(parts) > 8 else BundleRenderMap
    return schema.model_validate(data)


def _proof_by_segment(parts, story):
    """Bind each retained ID and every side of every link to its own segment."""
    if len(story.transitions) != len(parts) - 1:
        raise ValueError("Missing wide transitions")
    groups = [{} for _ in parts]
    seen = set()
    for span in story.retained:
        key = span.evidence_id
        if key in seen or not key.startswith(span.episode_id + ":"):
            raise ValueError("Duplicate or inconsistent retained evidence")
        seen.add(key)
        for i, part in enumerate(parts):
            if (span.episode_id == part.episode_id
                    and part.source_start_ms <= span.start_ms < span.end_ms <= part.source_end_ms):
                groups[i][key] = span
                break
        else:
            raise ValueError("Retained evidence outside the edit")
    for i, group in enumerate(groups):
        entry = story.opening if i == 0 else story.transitions[i - 1].entry
        tail = story.payoff if i == len(parts) - 1 else story.transitions[i].setup
        if (not 1 <= len(group) <= 3 or group.get(entry.evidence_id) != entry
                or group.get(tail.evidence_id) != tail):
            raise ValueError("Invalid evidence at a wide transition")
    return groups


def _read_plan(data):
    render_map = load_render_map(_object(data).get("render_map"))
    if not isinstance(render_map, _WideMap):
        return EditPlan.model_validate({**data, "render_map": render_map}), None
    story = _WideProof.model_validate(_object(data.get("story")))
    plan = EditPlan.model_validate({**data, "render_map": render_map, "story": story})
    return plan, _proof_by_segment(render_map.segments, story)


def load_plan(data) -> EditPlan:
    """Read a serialized plan without relaxing the standard eight-run schema."""
    return _read_plan(data)[0]


def load_decision(data) -> Decision:
    selected = _object(_object(data).get("selected"))
    plan, groups = _read_plan(selected.get("plan"))
    decision = Decision.model_validate({**data, "selected": {**selected, "plan": plan}})
    if groups is None:
        return decision
    story = plan.story
    if not {s.evidence_id for s in story.retained}.issubset(decision.review_ids):
        raise ValueError("Missing wide review evidence")
    for i, (anchor, group) in enumerate(zip(decision.selected.anchors, groups, strict=True)):
        setup = anchor.setup if anchor.setup is not None else anchor.last
        if set(group) != {anchor.first, anchor.last, setup}:
            raise ValueError("Anchors do not match the retained evidence")
        first, last = group[anchor.first], group[anchor.last]
        entry = min((first, group[setup]), key=lambda s: s.start_ms)
        expected_entry = story.opening if i == 0 else story.transitions[i - 1].entry
        expected_tail = story.payoff if i == len(groups) - 1 else story.transitions[i].setup
        if (first.start_ms > last.start_ms or entry != expected_entry
                or (last if i == len(groups) - 1 else group[setup]) != expected_tail):
            raise ValueError("Anchors do not match the story")
    return decision


def load_clip(data) -> BundleRenderedClip:
    render_map = load_render_map(_object(data).get("render_map"))
    clip = BundleRenderedClip.model_validate({**data, "render_map": render_map})
    if isinstance(render_map, _WideMap) and (
        clip.duration_ms != render_map.segments[-1].output_end_ms or clip.media.kind != "video"
        or (clip.subtitle and clip.subtitle.kind != "subtitle")
    ):
        raise ValueError("Invalid wide clip metadata")
    return clip
