"""Re-budget a protected edit around supported dialogue scenes, in source order."""

from copy import copy
from dataclasses import dataclass
from itertools import pairwise

from auto_clip.editing.output_first import MAX_MS, TARGET_MS
from auto_clip.enhanced.continuity import Continuity
from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.ending import Ending
from auto_clip.enhanced.event_review import CriticalEvents
from auto_clip.enhanced.exchanges import Exchange
from auto_clip.enhanced.scenes import build_scenes
from auto_clip.enhanced.subtitles import words


@dataclass(frozen=True)
class CutSet:
    anchors: tuple = ()
    seen: frozenset = frozenset()
    duration: int = 0


def _blocks(source, lines):
    """Do not strand a singleton after a reaction pause, or a very short final word."""
    groups = [s.dialogue_ids for s in build_scenes((source,)) if s.dialogue_ids]
    merged = []
    for pos, refs in enumerate(groups):
        if merged:
            prior = merged[-1]
            gap = lines[refs[0]][0] - lines[prior[-1]][1]
            tiny = lines[prior[-1]][1] - lines[prior[-1]][0] < 100
            if gap <= 5500 and (
                len(prior) == 1 or (len(refs) == 1 and (gap <= 1200 or pos == len(groups) - 1))
                or tiny or (pos == len(groups) - 1 and lines[prior[-1]][1] - lines[prior[0]][0] < 5000)
            ):
                merged[-1] += refs
                continue
        merged.append(refs)
    return merged


class Mainline:
    """One challenger slot, independent of the additive planner and the protected base."""

    criteria = ("story_scenes", "story_focus", "cited_links", "dialogue_chains", "missing_setup",
                "supported_ending")

    def __init__(self, sources, base, exchanges):
        self.x = copy(exchanges)
        self.x.items = list(exchanges.items)
        self.bounds, self.intent = exchanges.bounds, exchanges.intent
        self.lines = exchanges.lines
        self.required = set(self.intent.required)
        self.focus = self.required | set(self.intent.highlights)
        self.guard = CriticalEvents(base.plan, sources, self.intent)
        # A self-contained line can bridge to the next episode when explicitly
        # linked to its opening. Keep that dependency in both planning and review.
        self.bridges = {
            link.cause: link.effect for link in self.intent.links
            if link.cause in self.lines and link.effect in self.lines
            and self.bounds.order.get(link.cause, -2) + 1 == self.bounds.order.get(link.effect)
            and self.lines[link.effect][0] < 5000
            and self.lines[link.cause][1] - self.lines[link.cause][0] >= 1000
            and self.lines[link.cause][2].endswith((".", "!", "?"))
        }
        self.blocks = []
        for src in sources:
            for group in _blocks(src, self.lines):
                if len(group) > 2 and group[-1] in self.bridges:
                    self.blocks.extend((group[:-1], group[-1:]))
                else:
                    self.blocks.append(group)
        self.continuity = Continuity(exchanges, self.blocks)
        self.ending = Ending(sources[-1], exchanges, self.blocks)
        self.groups = [ids for block in self.blocks if (ids := self.focus.intersection(block))]
        self.redundant = set(self.intent.redundant)
        self.proposals = {k for p in self.intent.candidates for a in p.segments
                          for k in (a.first, a.last, a.setup) if k}
        self.support = exchanges.refs | exchanges.confirmed | self.proposals | self.continuity.ids
        self.support.update(self.ending.tail)
        if self.ending.repeated:
            for ref, refs in self.ending.setups:
                self.support.add(ref)
                if not any(item.refs == refs for item in self.x.items):
                    self.x.items.append(Exchange(ref.rsplit(":", 1)[0], refs, None, (ref,)))
        self.support.update(k for item in exchanges.items for k in (item.refs[0], item.refs[-1])
                            if item.bridge)
        self.connectors = {}
        # Without caption evidence a short intervening exchange may have no
        # standalone support. It can only travel inside a continuous shot
        # between two supported blocks, with its entire duration charged.
        for left, middle, right in zip(self.blocks, self.blocks[1:], self.blocks[2:]):
            ep = middle[0].rsplit(":", 1)[0]
            if (self.x.confirmed.intersection(self.bounds.dialogue[ep])
                    or self.support.intersection(middle) or self.redundant.intersection(middle)
                    or not self.support.intersection(left) or not self.support.intersection(right)
                    or self.bounds.order[left[-1]] != self.bounds.order[right[0]]):
                continue
            start, stop = self.lines[middle[0]][0], self.lines[middle[-1]][1]
            if (0 <= start - self.lines[left[-1]][1] <= 6000 and stop - start <= 15000
                    and 0 <= self.lines[right[0]][0] - stop <= 6000):
                self.connectors[left[-1], right[0]] = middle
        # A complete question and its multi-line answer can stand on their own
        # inside a longer scene. Apply the same minimums as the full exchanges.
        for group in self.blocks:
            for i in range(len(group) - 3, 0, -1):
                key = group[i]
                refs = group[i:]
                if (self.lines[key][2].strip().endswith("?")
                        and self.lines[refs[-1]][2].strip().endswith((".", "!"))
                        and self.lines[refs[-1]][1] - self.lines[key][0] >= 4000
                        and sum(self.lines[k][1] - self.lines[k][0] for k in refs) >= 1800
                        and sum(len(words(self.lines[k][2])) >= 3 for k in refs) >= 2
                        and self.focus.intersection(refs[1:])
                        and self.bounds.cuts[key][2]):
                    item = Exchange(key.rsplit(":", 1)[0], refs, None,
                                    tuple(k for k in refs if k in self.focus))
                    if item not in self.x.items:
                        self.x.items.append(item)
                    break

    def _marks(self, seen):
        return sum(group <= seen for group in self.groups), len(self.focus & seen)

    def _story_score(self, seen):
        return (*self._marks(seen), *self.continuity.score(seen))

    def _choices(self, group):
        locked = self.guard.locked.intersection(group)
        protected = [s for s in self.guard.protected_scenes if s.intersection(group)]
        if not locked and not protected:
            yield ()
            if not self.support.intersection(group):
                return
        # A condensed version may remove only the flanks. Never splice out
        # words between two cited turns or split a required scene into tokens.
        cited = (self.x.refs | self.continuity.ids).intersection(group) | locked
        if not cited:
            cited = self.x.confirmed.intersection(group)
        options = [group]
        if cited:
            start = min(group.index(k) for k in cited)
            end = max(group.index(k) for k in cited)
            if start == end:
                start, end = max(0, start - 1), min(len(group) - 1, end + 1)
            # Keep a question with its answer and join ASR sentence fragments.
            if (start and self.lines[group[start - 1]][2].strip().endswith("?")
                    and self.lines[group[start]][0] - self.lines[group[start - 1]][1] <= 2500
                    and "?" not in self.lines[group[start]][2]):
                start -= 1
            while (start and self.lines[group[start]][0] - self.lines[group[start - 1]][1] < 120
                   and not self.lines[group[start - 1]][2].strip().endswith((".", "!", "?"))):
                start -= 1
            while (end + 1 < len(group) and not self.lines[group[end]][2].strip().endswith((".", "!", "?"))
                   and self.lines[group[end + 1]][0] - self.lines[group[end]][1] < 1000):
                end += 1
            options.append(group[start:end + 1])
        if protected and not locked:
            options.extend((group[:2], group[-2:]))
            # The baseline can end after a single response in the next group.
            # Preserve that response only as a continuation of its original setup.
            if any(group[0] in scene for scene in protected):
                options.append(group[:1])
        for refs in dict.fromkeys(options):
            if (not self.bounds.cuts[refs[0]][2]
                    or any(self.lines[k][1] - self.lines[k][0] < 100 for k in (refs[0], refs[-1]))
                    or any(not s.intersection(refs) for s in protected)):
                continue
            yield refs

    def _append(self, state, refs, limit):
        if not refs:
            yield state
            return
        new = Anchor(first=refs[0], last=refs[-1])
        ep, start, end = self.bounds.interval(new)
        seen = state.seen.union(refs)
        gap = None
        if state.anchors:
            last = state.anchors[-1]
            prev, _, stop = self.bounds.interval(last)
            if prev == ep:
                gap = start - stop
                middle = self.connectors.get((last.last, refs[0]), ())
                if middle or (0 <= gap <= 6000 and self.next_ref.get(last.last) == refs[0]):
                    duration = state.duration + end - stop
                    if duration <= MAX_MS:
                        joined = Anchor(first=last.first, last=new.last)
                        yield CutSet((*state.anchors[:-1], joined), seen.union(middle), duration)
        if ((len(refs) >= 2 or refs[0] in self.bridges) and len(state.anchors) < limit
                and (gap is None or gap >= 1200)):
            duration = state.duration + end - start
            if duration <= MAX_MS:
                yield CutSet((*state.anchors, new), seen, duration)

    def _rank(self, state):
        seen = state.seen
        last = state.anchors[-1].last if state.anchors else None
        hook, _ = self.ending.assess(seen, last_ref=last)
        return (
            len({self.bounds.order[k] for k in seen}), *self._story_score(seen),
            hook,
            len(seen & self.required), len(seen & self.x.confirmed),
            -len(seen & self.redundant), -len(state.anchors),
        )

    def _prune(self, states):
        # Keep capacity for later episodes. A single greedy prefix can exhaust
        # the whole budget before an unresolved thread becomes visible.
        bins = {}
        for state in states:
            bucket = (len(state.anchors), state.duration // 2000,
                      state.anchors[-1].last if state.anchors else None)
            rank = self._rank(state)
            if bucket not in bins or rank > bins[bucket][0]:
                bins[bucket] = rank, state
        ranked = sorted(bins.values(), key=lambda row: row[0], reverse=True)
        return [s for _, s in ranked[:512]]

    def describe(self, plan):
        spans = [(p.episode_index, p.source_start_ms, p.source_end_ms)
                 for p in plan.render_map.segments]
        seen = self.x._placed(spans)
        hook = self.ending.describe(plan, self.x, seen)
        return {
            "score": [*self._story_score(seen), hook["score"]],
            "ending": hook,
            "chains": self.continuity.report(seen),
            "missing_required": sorted(self.required - seen),
            "retained_redundant": sorted(self.redundant & seen),
            "review": sorted(((self.focus | self.continuity.ids) & seen).union(hook["review"])),
        }

    def propose(self, base, policy, audit):
        audit.update(locked=sorted(self.guard.locked), groups=[sorted(g) for g in self.groups])
        if (len(self.groups) < 2 or not self.required <= self.lines.keys()
                or not self.guard.locked <= self.lines.keys() or len(self.blocks) > 64):
            audit["reason"] = "insufficient_dialogue_or_search_limit"
            return
        self.next_ref = {a: b for ids in self.bounds.dialogue.values() for a, b in pairwise(ids)}
        states = [CutSet()]
        for group in self.blocks:
            choices = tuple(self._choices(group))
            states = self._prune(
                result for current in states for choice in choices
                for result in self._append(current, choice, policy.max_segments)
            )
            if not states:
                break
        minimum = min(TARGET_MS, base.plan.duration_ms)
        ranked = []
        for state in states:
            if not minimum <= state.duration <= MAX_MS or len(state.anchors) < 2:
                continue
            spans = [self.bounds.interval(a) for a in state.anchors]
            seen, covered = self.x._covered(spans)
            if (len({i for i, _, _ in spans}) < 2 or not self.guard.locked <= seen
                    or any(a.first == a.last and self.bridges.get(a.first) not in seen
                           for a in state.anchors)
                    or any(not scene.intersection(seen) for scene in self.guard.protected_scenes)):
                continue
            ranked.append(((int(state.duration >= TARGET_MS), len({x.episode for x in covered}),
                            *self._rank(state)), state))
        audit["feasible_states"] = len(ranked)
        if not ranked:
            audit["reason"] = "no_safe_compaction"
            return
        for _, state in sorted(ranked, key=lambda row: row[0], reverse=True)[:3]:
            yield "mainline", state.anchors
