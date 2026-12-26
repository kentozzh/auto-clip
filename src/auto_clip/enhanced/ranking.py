"""Compare verified candidates with a stable, inspectable order."""

from itertools import zip_longest

from auto_clip.editing.output_first import MAX_MS, TARGET_MS
from auto_clip.enhanced.contracts import Decision
from auto_clip.enhanced.event_review import CriticalEvents
from auto_clip.enhanced.highlights import coverage
from auto_clip.enhanced.localization import retained_ids
from auto_clip.enhanced.repair import source_intervals

CRITERIA = (
    "target_duration", "dialogue_integrity", "episode_coverage", "complete_ending",
    "required", "links", "opening_and_ending",
    "highlights", "caption_confirmed", "redundancy", "continuity",
)


def _score(plan, sources, intent, issues, compare_continuity, supported, report):
    retained = coverage(plan, sources, intent)
    confirmed = [i.kind for i in issues if i.confirmed]
    return (
        int(plan.duration_ms >= TARGET_MS), -confirmed.count("split_dialogue"),
        len(report["episodes"]), -int(report.get("isolated_tail", False)),
        retained["required"], retained["links"], retained["opening"] + retained["ending"],
        retained["highlights"], len(supported), -retained["redundant"],
        -sum(kind in {"jump_cut", "cut_action"} for kind in confirmed) if compare_continuity else 0,
    )


def changed_segments(before, after):
    pairs = zip_longest(source_intervals(before), source_intervals(after))
    return tuple(index for index, (old, new) in enumerate(pairs, 1) if old != new)


def criteria_for(mainline, identities=None):
    if not mainline:
        return CRITERIA
    extra = ("identity_tracks",) if identities else ()
    return (*CRITERIA[:4], *mainline.criteria, *CRITERIA[4:-2], *extra, *CRITERIA[-2:])


def select_best(pool, findings, sources, intent, contexts=(), *, confirmed=(), exchanges=None,
                mainline=None, identities=None):
    base = pool[0].plan
    if mainline:
        exchanges = mainline.x
    best = pool[0]
    scores = {}
    critical = CriticalEvents(base, sources, intent)
    blocked, review_ids = {}, ()
    observed = {(p.episode_id, p.ms) for p in contexts if "signals_unavailable" not in p.errors}
    comparable = all(
        (part.episode_id, edge) in observed
        for item in pool for part in item.plan.render_map.segments
        for edge in (part.source_start_ms, part.source_end_ms)
    )
    for item in pool:
        plan = item.plan
        refs = ()
        if (not plan.story or plan.bundle_hash != base.bundle_hash
                or not min(base.duration_ms, TARGET_MS) <= plan.duration_ms <= MAX_MS
                or plan.candidate_id not in findings):
            continue
        plan.story.coverage(plan.render_map.segments)
        if item is not pool[0]:
            lost, refs = critical.assess(plan)
            if lost:
                blocked[plan.candidate_id] = lost
                continue
        supported = retained_ids(plan, sources, confirmed)
        report = exchanges.report(plan) if exchanges else {"episodes": [], "exchanges": []}
        score = _score(
            plan, sources, intent, findings[plan.candidate_id], comparable, supported,
            report,
        )
        extra = mainline.describe(plan) if mainline else {"score": [], "review": []}
        names = (len(identities.tracks(plan)),) if mainline and identities else ()
        scores[plan.candidate_id] = (*score[:4], *extra["score"], *score[4:-2], *names, *score[-2:])
        current, incumbent = scores[plan.candidate_id], scores[best.plan.candidate_id]
        if current > incumbent or (
            current == incumbent and best.plan.candidate_id.startswith("story-")
            and not plan.candidate_id.startswith("story-")
        ):
            boundaries = {key for x in report["exchanges"]
                          for key in (x["first"], x["last"], x["bridge"]) if key}
            boundaries.update(k for pair in report.get("response_pairs", ()) for k in pair)
            boundaries.update(extra["review"])
            best, review_ids = item, tuple(sorted(set(refs).union(supported, boundaries)))
    original = scores[base.candidate_id]
    winner = scores[best.plan.candidate_id]
    reason = next((name for name, a, b in zip(criteria_for(mainline, identities), original, winner, strict=True)
                   if a != b), "no_gain")
    return Decision(selected=best, scores=scores, reason=reason, blocked=blocked, review_ids=review_ids,
                    changed_segments=changed_segments(base, best.plan))
