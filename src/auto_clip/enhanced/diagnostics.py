"""Inspect compiled source intervals. Supplemental text never creates a selectable ID."""

from itertools import pairwise

from auto_clip.editing.output_first_story import (
    MAX_VISUAL_STORY_ANCHOR_MS,
    STORY_ENTRY_WINDOW_MS,
    story_evidence,
)
from auto_clip.enhanced.contracts import Candidate, CutContext, CutIssue, Intent


def _issue(index, kind, edge, ref=None, *, confirmed=True):
    return CutIssue(segment=index, kind=kind, edge=edge, evidence=ref, confirmed=confirmed)


def _missing(parts, span, kind, *, fallback):
    # Address the closest matching retained run, including gaps between same-episode cuts.
    choices = []
    for i, part in enumerate(parts):
        if part.episode_id != span.episode_id:
            continue
        if span.start_ms < part.source_start_ms:
            edge = "setup" if kind == "missing_cause" else "first"
            choices.append((part.source_start_ms - span.start_ms, i, edge))
        if span.end_ms > part.source_end_ms:
            choices.append((span.end_ms - part.source_end_ms, i, "last"))
    if not choices:
        # Adding an entirely new scene requires a complete proposal, not an anchor patch.
        return _issue(fallback, kind, "first" if kind == "missing_cause" else "last")
    _, index, edge = min(choices)
    return _issue(index, kind, edge, span.evidence_id)


def _narrative(parts, evidence, intent, order):
    placed = {
        ref: i
        for i, part in enumerate(parts)
        for ref, span in evidence.items()
        if span.episode_id == part.episode_id
        and part.source_start_ms <= span.start_ms < span.end_ms <= part.source_end_ms
    }
    for link in intent.links:
        cause, effect = evidence.get(link.cause), evidence.get(link.effect)
        if not cause or not effect:
            continue
        if (order[cause.episode_id], cause.start_ms) >= (order[effect.episode_id], effect.start_ms):
            continue
        if link.cause in placed and link.effect not in placed:
            yield _missing(parts, effect, "missing_effect", fallback=placed[link.cause])
        if link.effect in placed and link.cause not in placed:
            yield _missing(parts, cause, "missing_cause", fallback=placed[link.effect])

    for name, ref, index, edge in (
        ("missing_opening", intent.opening, 0, "first"),
        ("missing_ending", intent.ending, len(parts) - 1, "last"),
    ):
        if ref not in evidence:
            continue
        span, part = evidence[ref], parts[index]
        distance = (
            span.start_ms - part.source_start_ms
            if edge == "first"
            else part.source_end_ms - span.end_ms
        )
        if placed.get(ref) != index or distance > STORY_ENTRY_WINDOW_MS:
            can_extend = span.episode_id == part.episode_id and distance < 0
            yield _issue(index, name, edge, ref if can_extend else None)
    for ref in intent.required:
        if ref in evidence and ref not in placed:
            yield _missing(parts, evidence[ref], "missing_required", fallback=0)
    for ref in intent.redundant:
        if ref in placed:
            yield _issue(placed[ref], "redundant", "first")


def _available(context):
    return context is not None and "signals_unavailable" not in context.errors


def _edge(index, edge, ms, source, evidence, context, actions):
    episode = source.episode.episode_id
    speech = source.transcript
    if speech and speech.trustworthy:
        for word in speech.words:
            if word.start_ms < ms < word.end_ms:
                key = f"{episode}:{word.utterance_id}"
                span = evidence.get(key)
                ref = key if span and span.start_ms < ms < span.end_ms else None
                yield _issue(index, "split_dialogue", edge, ref)
                break
    if not context:
        return
    # A subtitle crossing a boundary can be a delayed caption or a title card.
    # Keep uncertain evidence visible without ranking it as a truncated word.
    if any(
        row.episode_id == episode
        and row.start_ms < ms < row.end_ms
        and (not row.selectable or row.alignment == "conflict")
        for row in context.dialogue
    ):
        yield _issue(index, "unknown", edge, confirmed=False)
    if (
        _available(context)
        and not any(abs(shot - ms) <= 80 for shot in context.shot_ms)
        and any(
            span.episode_id == episode and span.start_ms + 100 < ms < span.end_ms - 100
            for span in actions
        )
    ):
        yield _issue(index, "cut_action", edge)


def diagnose(candidate: Candidate, sources, intent: Intent, contexts=()) -> tuple[CutIssue, ...]:
    parts = candidate.plan.render_map.segments
    by_id = {s.episode.episode_id: s for s in sources}
    order = {key: s.episode.episode_index for key, s in by_id.items()}
    evidence = story_evidence(sources, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS)
    points: dict[tuple[str, int], CutContext] = {(p.episode_id, p.ms): p for p in contexts}
    # Only specifically cited, short visual beats support a cut-action warning.
    cited = {*intent.highlights, *intent.required, intent.opening, intent.ending}
    cited.update(ref for link in intent.links for ref in (link.cause, link.effect))
    actions = [
        span
        for ref, span in evidence.items()
        if ref in cited
        and ref.startswith(span.episode_id + ":v")
        and span.end_ms - span.start_ms <= 3000
    ]
    issues = []
    for i, part in enumerate(parts):
        episode = part.episode_id
        for edge, ms in (("first", part.source_start_ms), ("last", part.source_end_ms)):
            issues.extend(
                _edge(i, edge, ms, by_id[episode], evidence, points.get((episode, ms)), actions)
            )
    issues.extend(_narrative(parts, evidence, intent, order))

    for i, (left, right) in enumerate(pairwise(parts)):
        end, start = left.source_end_ms, right.source_start_ms
        if left.episode_id != right.episode_id or not 0 < start - end <= 500:
            continue
        pair = [points.get((left.episode_id, time)) for time in (end, start)]
        if not all(_available(p) for p in pair):
            issues.append(_issue(i, "jump_cut", "last", confirmed=False))
        elif not any(
            end - 80 <= shot <= start + 80 for p in pair for shot in p.shot_ms
        ) and not any(
            quiet.start_ms <= end and start <= quiet.end_ms for p in pair for quiet in p.silence
        ):
            issues.append(_issue(i, "jump_cut", "last"))
    return tuple(dict.fromkeys(issues))
