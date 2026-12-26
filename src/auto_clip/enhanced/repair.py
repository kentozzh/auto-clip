"""One adjacent anchor edit, verified on the compiled source mapping."""

from auto_clip.editing.output_first import TARGET_MS
from auto_clip.editing.output_first_story import MAX_VISUAL_STORY_ANCHOR_MS, story_evidence
from auto_clip.enhanced.contracts import Candidate
from auto_clip.enhanced.decisions import compile_option


def source_intervals(plan):
    # A change to the first segment shifts every following output timestamp. Compare
    # the native PTS and source hashes, not those shifted output offsets.
    return tuple(s.model_dump(exclude={"output_start_ms", "output_end_ms"})
                 for s in plan.render_map.segments)


def verify_change(before, after, index):
    if not before.story or not after.story or before.bundle_hash != after.bundle_hash:
        return False
    old, new = source_intervals(before), source_intervals(after)
    if len(old) != len(new) or len({p["episode_id"] for p in new}) < 2:
        return False
    if [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b] != [index]:
        return False
    if after.duration_ms < min(before.duration_ms, TARGET_MS):
        return False
    try:
        before.story.coverage(after.render_map.segments)
        after.story.coverage(after.render_map.segments)
    except ValueError:
        return False
    return True


def try_repair(candidate, issues, sources, policy):
    parts = candidate.plan.render_map.segments
    anchors = candidate.anchors
    if (not issues or candidate.repair_id or candidate.origin == "repair"
            or len(anchors) != len(parts) or len(parts) > policy.max_segments):
        return None
    # Extension, merging and repairs can destroy the correspondence between a
    # returned anchor row and the final intervals. Require an exact reproduction.
    before = candidate.plan
    original = compile_option(anchors, sources, before.bundle_hash, policy, before.candidate_id)
    if original != before:
        return None
    evidence = story_evidence(sources, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS)
    for problem in issues:
        index, edge, new = problem.segment, problem.edge, problem.evidence
        if not problem.confirmed or index >= len(parts) or new not in evidence:
            continue
        old = getattr(anchors[index], edge)
        if old is None and edge == "setup":
            old = anchors[index].first
        ordered = [
            span.evidence_id for span in sorted(evidence.values(), key=lambda s: (s.start_ms, s.end_ms))
            if span.episode_id == parts[index].episode_id
        ]
        if old not in ordered or new not in ordered or abs(ordered.index(old) - ordered.index(new)) != 1:
            continue
        changed = list(anchors)
        changed[index] = anchors[index].model_copy(update={edge: new})
        after = compile_option(changed, sources, before.bundle_hash, policy, before.candidate_id + "-fix")
        if after and verify_change(before, after, index):
            return Candidate(plan=after, anchors=tuple(changed), origin="repair",
                             round_no=candidate.round_no)
    return None


def inspect_candidates(candidates, sources, intent, contexts, policy, *, arc=None):
    from auto_clip.enhanced.arc import aligned_for_review
    from auto_clip.enhanced.diagnostics import diagnose

    pool, findings, changes = [], {}, []
    limit = policy.max_candidates
    for original in candidates:
        if len(pool) == limit:
            break
        if any(x.plan.render_map == original.plan.render_map for x in pool):
            continue
        key = original.plan.candidate_id
        checked_sources = aligned_for_review(original, sources, arc) if arc else sources
        issues = diagnose(original, checked_sources, intent, contexts)
        pool.append(original)
        findings[key] = issues
        if len(pool) == limit:
            continue
        # The protected cut and the single mainline challenger must both reach
        # scoring, even when a two-candidate policy leaves no room for repairs.
        if (limit == 2 and len(pool) == 1 and len(candidates) > 1
                and candidates[1].plan.candidate_id.startswith("story-")):
            continue
        repaired = try_repair(original, issues, sources, policy)
        if not repaired or any(x.plan.render_map == repaired.plan.render_map for x in pool):
            continue
        checked = diagnose(repaired, sources, intent, contexts)
        if not {i for i in checked if i.confirmed} < {i for i in issues if i.confirmed}:
            continue
        for i, (a, b) in enumerate(zip(original.anchors, repaired.anchors, strict=True)):
            for field in ("first", "last", "setup"):
                if getattr(a, field) != getattr(b, field):
                    changes.append({
                        "from": key, "to": repaired.plan.candidate_id, "segment": i + 1,
                        "field": field, "old": getattr(a, field), "new": getattr(b, field),
                        "resolved": sorted({issue.kind for issue in issues
                                            if issue.confirmed and issue not in checked}),
                    })
        pool.append(repaired)
        findings[repaired.plan.candidate_id] = checked
    return tuple(pool), findings, changes
