"""Budget proposals on the same speech- and frame-aligned bounds as the planner."""

from auto_clip.editing.output_first import MAX_MS, TARGET_MS, _planning_evidence
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.scenes import build_scenes


def budget_for(plan):
    return {
        "minimum_ms": min(TARGET_MS, plan.duration_ms), "maximum_ms": MAX_MS,
        "remaining_ms": MAX_MS - plan.duration_ms,
        "retained": [
            [p.episode_id, p.source_start_ms, p.source_end_ms,
             p.output_end_ms - p.output_start_ms] for p in plan.render_map.segments
        ],
    }


class Bounds:
    def __init__(self, sources):
        self.cuts, self.order, self.dialogue = {}, {}, {}
        for source in sources:
            row = _planning_evidence(source)
            self.cuts.update(row["cut_bounds"])
            ep = row["episode_index"]
            self.order.update(dict.fromkeys(row["cut_bounds"], ep))
            self.dialogue[row["episode_id"]] = [line[0] for line in row["dialogue"]]

    def interval(self, a):
        keys = [a.first, a.last] + ([a.setup] if a.setup else [])
        return (self.order[a.first], min(self.cuts[k][0] for k in keys),
                max(self.cuts[k][1] for k in keys))

    def estimate(self, anchors):
        merged = []
        for ep, start, end in sorted(self.interval(a) for a in anchors):
            if merged and merged[-1][0] == ep and start <= merged[-1][2]:
                end = max(merged[-1][2], end)
                start = merged.pop()[1]
            merged.append((ep, start, end))
        return sum(end - start for _, start, end in merged)

    def protected(self, anchors, refs):
        spans = [self.interval(a) for a in anchors]
        return {k for k in refs if k in self.cuts and any(
            self.order[k] == ep and start <= self.cuts[k][0] and self.cuts[k][1] <= end
            for ep, start, end in spans
        )}

    def reduced(self, anchors, intent, minimum):
        """Drop optional runs only. Never trim a cited line, setup or end in seconds."""
        refs = set(intent.required) | {intent.opening, intent.ending}
        refs.update(k for link in intent.links for k in (link.cause, link.effect))
        refs.update(a.setup for a in anchors if a.setup)
        locked = self.protected(anchors, refs)
        while len(anchors) > 2:
            choices = []
            for i in range(1, len(anchors) - 1):
                option = anchors[:i] + anchors[i + 1:]
                if self.protected(option, locked) != locked:
                    continue
                if len({self.order[a.first] for a in option}) < 2:
                    continue
                estimate = self.estimate(option)
                if estimate >= minimum:
                    choices.append((estimate > MAX_MS, abs(MAX_MS - estimate), i, option))
            if not choices:
                return
            anchors = min(choices)[-1]
            if self.estimate(anchors) <= MAX_MS:
                yield anchors
                return

    def retained(self, base):
        if base.anchors and all(
            k in self.cuts for a in base.anchors for k in (a.first, a.last, a.setup) if k
        ):
            return base.anchors
        # The old selection may cite a quarantined clock. Rebuild from complete
        # spoken lines within its actual footage, never from the suspect IDs.
        rows = []
        for part in base.plan.render_map.segments:
            left, right = part.source_start_ms, part.source_end_ms
            keys = [k for k in self.dialogue[part.episode_id] if k in self.cuts
                    and left <= self.cuts[k][0] and self.cuts[k][1] <= right]
            if (not keys or not self.cuts[keys[0]][2] or self.cuts[keys[0]][0] - left > 5000
                    or right - self.cuts[keys[-1]][1] > 5000):
                return ()
            rows.append(Anchor(first=keys[0], last=keys[-1]))
        return tuple(rows)

    def additions(self, base, intent, sources):
        """Try one dialogue scene at a time, inside a gap between retained scenes."""
        rows = self.retained(base)
        if not rows:
            return
        spans = [self.interval(a) for a in rows]
        missing = set(intent.required) - self.protected(rows, intent.required)
        if not missing:
            return
        for scene in build_scenes(sources):
            ids = scene.dialogue_ids
            if not missing.intersection(ids) or not self.cuts[ids[0]][2]:
                continue
            addition = Anchor(first=ids[0], last=ids[-1])
            ep, start, end = self.interval(addition)
            # No isolated suffix from a new episode. An insertion must have a
            # following scene, or be a continuation within the same episode.
            if ep > spans[-1][0] or ep < spans[0][0] or end - start < 1000:
                continue
            if any(ep == n and lo < end and hi > start for n, lo, hi in spans):
                continue
            yield tuple(sorted((*rows, addition), key=self.interval))
