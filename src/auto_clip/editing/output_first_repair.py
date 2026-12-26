"""Offer the editor checked revisions of its own rejected scenes on the second call."""

from itertools import combinations, product

from pydantic import ValidationError

from auto_clip.editing.output_first import (
    MAX_MS,
    TARGET_MS,
    _BeatCandidate,
    _BeatSegment,
    _compile_beat_candidate,
)
from auto_clip.editing.output_first_story import (
    MAX_VISUAL_STORY_ANCHOR_MS,
    STORY_ENTRY_WINDOW_MS,
    story_evidence,
)


def _scene_variants(segments):
    # Retain whole scenes when possible. For a two-scene alternative the editor
    # can also keep just a beat it explicitly selected as first or last.
    for count in range(len(segments), 1, -1):
        for subset in combinations(segments, count):
            yield subset
            if count == 2:
                choices = [
                    dict.fromkeys((part, _BeatSegment(first=part.first, last=part.first, setup=part.setup),
                                   _BeatSegment(first=part.last, last=part.last, setup=part.setup)))
                    for part in subset
                ]
                yield from product(*choices)


def _interior_variants(scenes, evidence, bounds):
    """Keep the opening and payoff when two selected scenes only need a shorter middle."""
    def duration(part):
        cuts = [bounds[k] for k in (part.first, part.last, part.setup or part.last)]
        ticks = cuts[0].axis.ms
        return ticks[max(c.end for c in cuts)] - ticks[min(c.start for c in cuts)]

    for left, right in combinations(scenes, 2):
        if evidence[left.first].episode_id == evidence[right.first].episode_id:
            continue
        lengths = (duration(left), duration(right))
        if sum(lengths) <= MAX_MS:
            continue
        for index, (part, edge) in enumerate(((left, "last"), (right, "first"))):
            first, last = evidence[part.first], evidence[part.last]
            choices = []
            for key, beat in evidence.items():
                if beat.episode_id != first.episode_id or not first.start_ms < beat.start_ms < last.start_ms:
                    continue
                if beat.end_ms > max(first.end_ms, last.end_ms):
                    continue
                cut = bounds[key]
                if edge == "first" and beat.start_ms - cut.axis.ms[cut.start] > STORY_ENTRY_WINDOW_MS:
                    continue
                revised = part.model_copy(update={edge: key})
                length = lengths[1 - index] + duration(revised)
                if TARGET_MS <= length <= MAX_MS:
                    choices.append((length, revised))
            for _, revised in sorted(choices, key=lambda item: item[0], reverse=True)[:3]:
                yield (revised, right) if index == 0 else (left, revised)


def _rank_checked(variants, axes, evidence, bundle_hash, original, ranked):
    for parts in dict.fromkeys(variants):
        if len({evidence[p.first].episode_id for p in parts}) < 2:
            continue
        try:
            plan = _compile_beat_candidate(_BeatCandidate(segments=parts), axes, evidence,
                                           "preview", bundle_hash)
        except ValueError:
            continue
        footage = tuple((s.episode_id, s.source_start_ms, s.source_end_ms)
                        for s in plan.render_map.segments)
        retained = sum(any(ep == evidence[k].episode_id and lo <= evidence[k].start_ms
                           and evidence[k].end_ms <= hi for ep, lo, hi in footage) for k in original)
        score = (plan.duration_ms >= TARGET_MS, retained / len(original), plan.duration_ms)
        if footage not in ranked or score > ranked[footage][0]:
            ranked[footage] = (score, parts, plan.duration_ms)


def repair_options(raw_candidates, sources, bundle_hash, *, max_segments, max_candidates):
    """All proposals require explicit model selection and normal compilation before delivery."""
    if not raw_candidates:
        return []
    axes = {s.episode.episode_id: s.frame_axis for s in sources}
    evidence = story_evidence(sources, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS)
    # Index genuine entry evidence by its *actual* opening frame. Substituting
    # an entry from this group preserves the start of the model-selected footage.
    entries = {}
    bounds = {}
    for key, span in evidence.items():
        axis = axes[span.episode_id]
        cut = axis.evidence_cut(span.start_ms, span.end_ms)
        bounds[key] = cut
        if span.start_ms - axis.ms[cut.start] <= STORY_ENTRY_WINDOW_MS:
            entries.setdefault((span.episode_id, cut.start), []).append(span)

    ranked = {}
    for raw in raw_candidates[:max_candidates]:
        try:
            candidate = _BeatCandidate.model_validate(raw)
        except ValidationError:
            continue
        if len(candidate.segments) > max_segments:
            continue
        scenes = []
        original = set()
        for part in candidate.segments:
            ids = (part.first, part.last, part.setup or part.last)
            if any(key not in evidence for key in ids):
                continue
            first, last, setup = (evidence[key] for key in ids)
            if len({s.episode_id for s in (first, last, setup)}) != 1:
                continue
            if last.start_ms < first.start_ms:
                part = part.model_copy(update={"first": part.last, "last": part.first})
                first, last = last, first
                setup = evidence[part.setup] if part.setup else last
            original.update(ids)
            head = min((first, setup), key=lambda s: s.start_ms)
            cut = bounds[head.evidence_id]
            if head.start_ms - cut.axis.ms[cut.start] > STORY_ENTRY_WINDOW_MS:
                scene_end = max(bounds[key].end for key in ids)
                leads = [
                    s for s in entries.get((head.episode_id, cut.start), ())
                    if s.start_ms <= head.start_ms and bounds[s.evidence_id].end <= scene_end
                ]
                if not leads:
                    continue
                lead = max(leads, key=lambda s: s.start_ms)
                part = part.model_copy(update={"first": lead.evidence_id})
            scenes.append(part)
        scenes.sort(key=lambda p: (
            axes[evidence[p.first].episode_id].source.episode.episode_index,
            min(evidence[p.first].start_ms, evidence[p.setup or p.last].start_ms),
        ))
        for variants in (_scene_variants(scenes), _interior_variants(scenes, evidence, bounds)):
            _rank_checked(variants, axes, evidence, bundle_hash, original, ranked)
    return [
        {"repair_id": f"revision-{i}", "duration_ms": duration, "source_intervals_ms": footage,
         "segments": [p.model_dump(exclude_none=True) for p in parts]}
        for i, (footage, (_, parts, duration)) in enumerate(
            sorted(ranked.items(), key=lambda item: item[1][0], reverse=True)[:max_candidates], 1
        )
    ]
