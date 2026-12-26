"""Budget complete dialogue exchanges across the input window, including missing episodes."""

from dataclasses import dataclass
from itertools import pairwise

from auto_clip.editing.output_first import MAX_MS, TARGET_MS, _planning_evidence
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.duration import Bounds
from auto_clip.enhanced.scenes import build_scenes
from auto_clip.enhanced.story import _DIRECTIVE, _RESPONSE
from auto_clip.enhanced.subtitles import words


@dataclass(frozen=True)
class Exchange:
    episode: str
    refs: tuple[str, ...]
    bridge: str | None
    support: tuple[str, ...]

    @property
    def anchor(self):
        return Anchor(first=self.refs[0], last=self.refs[-1])


def _groups(source, lines):
    """Keep short replies with their setup, including after a pause for reaction."""
    groups = [s.dialogue_ids for s in build_scenes((source,)) if s.dialogue_ids]
    for i, refs in enumerate(groups):
        if len(refs) < 2:
            continue
        start, end = lines[refs[0]][0], lines[refs[-1]][1]
        if i and len(groups[i - 1]) == 1 and start - lines[groups[i - 1][-1]][1] <= 5500:
            refs = groups[i - 1] + refs
        if i + 1 < len(groups):
            nxt = groups[i + 1]
            gap = lines[nxt[0]][0] - end
            if (lines[refs[-1]][1] - lines[refs[-1]][0] < 100 and gap <= 4000
                    or len(nxt) == 1 and gap <= 5500
                    or (end - start < 5000 and gap <= 5500 and i + 2 == len(groups))):
                refs += nxt
        left, right = lines[refs[0]][0], lines[refs[-1]][1]
        if (4000 <= right - left <= 32000
                and min(lines[k][1] - lines[k][0] for k in (refs[0], refs[-1])) >= 100
                and sum(lines[k][1] - lines[k][0] for k in refs) >= 1800
                and sum(len(words(lines[k][2])) >= 3 for k in refs) >= 2):
            yield refs


def _combine(bounds, rows, extra, limit):
    """Coalesce overlapping additions. Close a short gap only when a slot is needed."""
    runs = sorted((*rows, extra), key=bounds.interval)
    while True:
        choices = []
        for i, (left, right) in enumerate(pairwise(runs)):
            n, _, end = bounds.interval(left)
            m, start, stop = bounds.interval(right)
            if n != m or left.setup or right.setup:
                continue
            if start <= end or (len(runs) > limit and start - end <= 6000):
                choices.append((start - end, i, left if end >= stop else
                                Anchor(first=left.first, last=right.last)))
        if not choices:
            return tuple(runs)
        _, i, merged = min(choices)
        runs[i:i + 2] = [merged]


class Exchanges:
    """Only an entire supported exchange in a single retained run earns coverage."""

    def __init__(self, sources, intent, confirmed=()):
        self.bounds = Bounds(sources)
        self.intent = intent
        self.confirmed = set(confirmed) - set(intent.redundant)
        self.refs = set(intent.required) | set(intent.highlights) | {intent.opening, intent.ending}
        self.refs.update(k for link in intent.links for k in (link.cause, link.effect))
        self.refs.discard(None)
        self.lines, self.items, self.replies = {}, [], []
        self.episodes = [s.episode.episode_id for s in sources]
        previous = None
        for src in sources:
            ep = src.episode.episode_id
            data = _planning_evidence(src)
            rows = data["dialogue"]
            self.lines.update({k: (a, b, t) for k, a, b, t in rows})
            if (previous and previous[0] + 1 == src.episode.episode_index
                    and _DIRECTIVE.search(self.lines[previous[1]][2])):
                responses = [k for k, a, _, t in rows if a <= 12000 and k not in intent.redundant
                             and len(words(t)) >= 3 and _RESPONSE.search(t)
                             and self.bounds.cuts.get(k, (0, 0, False))[2]]
                if len(responses) == 1:
                    self.replies.append(Exchange(ep, tuple(responses), previous[1], ()))
            for ids in _groups(src, self.lines):
                if not self.bounds.cuts[ids[0]][2] or set(ids) <= set(intent.redundant):
                    continue
                support = tuple(k for k in ids if k in self.refs or k in self.confirmed)
                bridge = None
                # A contiguous episode boundary may supply context even when
                # the model's required list stopped in a previous episode.
                if (previous and previous[0] + 1 == src.episode.episode_index
                        and self.lines[ids[0]][0] - src.video_presentation.start_ms <= 5000):
                    replay = any(len(words(self.lines[k][2])) >= 5
                                 and " " + " ".join(words(self.lines[k][2])) + " " in previous[2]
                                 for k in ids)
                    if not replay:
                        bridge = previous[1]
                if support or bridge:
                    self.items.append(Exchange(ep, ids, bridge, support))
                    for a, b in pairwise(ids):
                        if (a in self.confirmed and self.bounds.cuts[a][2]
                                and self.lines[b][0] - self.lines[a][1] <= 1500
                                and _DIRECTIVE.search(self.lines[a][2])
                                and _RESPONSE.search(self.lines[b][2])):
                            self.replies.append(Exchange(ep, (a, b), None, (a,)))
            previous = None
            if rows and src.video_presentation.end_ms - rows[-1][2] <= 2000:
                tail = " ".join(" ".join(words(t)) for _, _, end, t in rows
                                if end >= rows[-1][2] - 20000)
                previous = (src.episode.episode_index, rows[-1][0], f" {tail} ")

    def _placed(self, spans):
        return {k for k, (start, end, _) in self.lines.items() if k in self.bounds.order
                and any(i == self.bounds.order[k] and a <= start and end <= b
                        for i, a, b in spans)}

    def _covered(self, spans):
        seen = self._placed(spans)
        result = []
        for item in self.items:
            if not item.support and item.bridge not in seen:
                continue
            first, last = item.refs[0], item.refs[-1]
            if any(i == self.bounds.order[first] and a <= self.lines[first][0]
                   and self.lines[last][1] <= b for i, a, b in spans):
                result.append(item)
        return seen, result

    def report(self, plan):
        spans = [(p.episode_index, p.source_start_ms, p.source_end_ms)
                 for p in plan.render_map.segments]
        seen, covered = self._covered(spans)
        episodes = [ep for ep in self.episodes if any(item.episode == ep for item in covered)]
        return {
            "episodes": episodes,
            "response_pairs": [[x.bridge, x.refs[0]] for x in self.replies
                               if x.bridge in seen and x.refs[0] in seen],
            "isolated_tail": any(
                item.refs[0] in seen and not seen.intersection(item.refs[1:])
                and item.episode == plan.render_map.segments[-1].episode_id
                and self.lines[item.refs[0]][0] >= spans[-1][1]
                for item in self.items
            ),
            "missing": [ep for ep in self.episodes if ep not in episodes],
            "exchanges": [{"episode": x.episode, "first": x.refs[0], "last": x.refs[-1],
                           "support": list(x.support), "bridge": x.bridge if x.bridge in seen else None}
                          for x in covered],
        }

    def _score(self, anchors):
        seen, covered = self._covered([self.bounds.interval(a) for a in anchors])
        return (
            int(self.bounds.estimate(anchors) >= TARGET_MS),
            len({x.episode for x in covered}),
            sum({link.cause, link.effect} <= seen for link in self.intent.links),
            len(seen.intersection(self.intent.required)),
            int(self.intent.ending in seen) + int(self.intent.opening in seen),
            sum(x.bridge in seen and x.refs[0] in seen for x in self.replies),
            sum(x.bridge in seen for x in covered),
            len(seen & self.confirmed),
            -len(seen.intersection(self.intent.redundant)),
            -len(anchors),
        )

    def proposals(self, base, policy, audit):
        rows = self.bounds.retained(base)
        audit["before"] = self.report(base.plan)
        audit["eligible"] = len(self.items)
        if not rows or not self.items:
            audit["reason"] = "no_retained_anchors" if not rows else "no_supported_exchange"
            return
        initial = self._score(rows)
        states = {rows: initial}
        # Limit both expansion and compilation regardless of source length.
        for item in self.items[:48] + self.replies[:8]:
            for current in tuple(states):
                # A short directive plus its immediate reply can introduce
                # another exchange, but cannot earn an episode on its own.
                if item in self.replies and not any(
                    self.bounds.order[a.first] == self.bounds.order[item.refs[0]] for a in current
                ):
                    continue
                candidate = _combine(self.bounds, current, item.anchor, policy.max_segments)
                if candidate in states or len(candidate) > policy.max_segments:
                    continue
                duration = self.bounds.estimate(candidate)
                if duration > MAX_MS:
                    continue
                visible = self.bounds.protected(candidate, [item.bridge]) if item.bridge else set()
                if not item.support and not visible:
                    continue
                states[candidate] = self._score(candidate)
            if len(states) > 64:
                states = dict(sorted(states.items(), key=lambda s: s[1], reverse=True)[:64])
        audit["states"] = len(states)
        choices = sorted((a for a in states if states[a] > initial), key=states.get, reverse=True)
        if not choices:
            audit["reason"] = "no_feasible_gain"
        for anchors in choices[:4]:
            yield "cross_episode", anchors
