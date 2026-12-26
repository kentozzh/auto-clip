"""Score only fully retained source intervals, after frame alignment and merging."""

from auto_clip.editing.output_first import EditPlan
from auto_clip.editing.output_first_story import (
    MAX_VISUAL_STORY_ANCHOR_MS,
    STORY_ENTRY_WINDOW_MS,
    story_evidence,
)
from auto_clip.enhanced.contracts import Intent


def coverage(plan: EditPlan, sources, intent: Intent) -> dict[str, int]:
    parts = plan.render_map.segments
    evidence = story_evidence(sources, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS)
    placed = {
        key: i for i, segment in enumerate(parts)
        for key, span in evidence.items()
        if span.episode_id == segment.episode_id
        and segment.source_start_ms <= span.start_ms < span.end_ms <= segment.source_end_ms
    }
    return {
        "links": sum(
            link.cause in placed and link.effect in placed and (
                (placed[link.cause], evidence[link.cause].start_ms)
                < (placed[link.effect], evidence[link.effect].start_ms)
            ) for link in set(intent.links)
        ),
        "required": len(placed.keys() & set(intent.required)),
        "opening": int(placed.get(intent.opening) == 0 and (
            evidence[intent.opening].start_ms - parts[0].source_start_ms <= STORY_ENTRY_WINDOW_MS
        )),
        "ending": int(placed.get(intent.ending) == len(parts) - 1 and (
            parts[-1].source_end_ms - evidence[intent.ending].end_ms <= STORY_ENTRY_WINDOW_MS
        )),
        "highlights": len(placed.keys() & set(intent.highlights)),
        "redundant": len(placed.keys() & set(intent.redundant)),
    }
