"""Restore natural lead-ins and releases at joins using only decoded source frames."""

from dataclasses import replace
from itertools import pairwise

from auto_clip.editing.output_first import FPS, MAX_MS, _cuts_from_plan, _mapping
from auto_clip.enhanced import beats
from auto_clip.enhanced.ranking import changed_segments


def _speech(cut, handles=()):
    start, end = cut.axis.ms[cut.start], cut.axis.ms[cut.end]
    lines = [u for u in cut.axis.utterances.values() if u.start_ms < end and start < u.end_ms]
    if not lines:
        return None
    first = min(lines, key=lambda u: u.start_ms)
    last = max(lines, key=lambda u: u.end_ms)
    lead, tail = first.start_ms - start, end - last.end_ms
    for h in handles:
        if h["sha256"] != cut.axis.source.episode.asset.sha256:
            continue
        if lead < 0 and h["side"] == "entry" and start == h["edge_ms"]:
            lead = h["onset_ms"] - start
        if tail < 0 and h["side"] == "exit" and end == h["edge_ms"]:
            tail = end - h["quiet_ms"][0]
    return (lead, tail, last.text.rstrip()) if min(lead, tail) >= 0 else None


def _steps(cut, context, direction, limit=240):
    """Moving outwards may expose ambience, never a neighbouring word or a new shot."""
    if not context or context.errors:
        return
    axis = cut.axis
    edge = cut.end if direction == 1 else cut.start
    origin = axis.ms[edge]
    if not axis.utterances or origin in context.shot_ms:
        return
    speech = [*axis.utterances.values(), *axis.source.transcript.words, *context.dialogue]
    shots = [direction * (point - origin) for point in context.shot_ms]
    limit = min([limit, context.radius_ms - 100, *(value for value in shots if value > 0)])
    for index in range(edge + direction, len(axis.ms) if direction == 1 else -1, direction):
        point = axis.ms[index]
        distance = abs(point - origin)
        if distance > limit:
            return
        a, b = sorted((origin, point))
        if any(line.start_ms < b and line.end_ms > a for line in speech):
            return
        if axis.speech_edges(index) != (index, index):
            return
        quiet = any(s.start_ms <= point <= s.end_ms for s in context.silence)
        yield distance, index, quiet or distance in shots


def _hold_short(cuts, points, limit):
    """Use a short reaction in the same shot, never a freeze or a repeated frame."""
    # Keep enough frames to separate the other joins under a tight budget.
    spare = limit - sum(c.frames for c in cuts) - 4 * (len(cuts) - 1)
    for pos, cut in enumerate(cuts):
        if spare <= 0 or not 1200 <= cut.length_ms < 3000 or not _speech(cut):
            continue
        for direction, edge in ((-1, "start"), (1, "end")):
            cut = cuts[pos]
            other = pos + direction
            if cut.length_ms >= 3000 or other < 0 or other >= len(cuts):
                continue
            point = cut.axis.ms[getattr(cut, edge)]
            ctx = points.get((cut.axis.source.episode.episode_id, point))
            if not ctx or ctx.radius_ms < 1500:
                continue
            room = 1320
            neighbour = cuts[other]
            if not _speech(neighbour):
                continue
            if neighbour.axis is cut.axis:
                boundary = neighbour.end if direction < 0 else neighbour.start
                room = min(room, abs(point - cut.axis.ms[boundary]) - 800)
            best = cut
            for _, frame, _ in _steps(cut, ctx, direction, room):
                moved = replace(cut, **{edge: frame})
                if moved.frames - cut.frames > spare or moved.length_ms > 3080:
                    break
                best = moved
                if best.length_ms >= 3000:
                    break
            cuts[pos] = best
            spare -= best.frames - cut.frames


def smooth(plan, sources, contexts, *, pacing=False, transitions=True, targets=None, turn=None,
           mapping=_mapping, handles=()):
    """Distribute spare frames across the tightest joins before lengthening any one pause."""
    cuts = _cuts_from_plan(plan, sources)
    original = cuts.copy()
    points = {(p.episode_id, p.ms): p for p in contexts}
    limit = (MAX_MS - 100) * FPS // 1000
    if pacing:
        _hold_short(cuts, points, limit)
    joins, steps = [], {}
    for i, (left, right) in enumerate(pairwise(cuts)):
        before, after = _speech(left, handles), _speech(right, handles)
        if turn:
            # A compacted exchange has two partial ASR rows. Its own handles
            # stay fixed. Only the opposite side of these joins may be extended.
            entry, exit_ = turn["entry"], turn["exit"]
            if (not after and right.axis.source.episode.asset.sha256 == turn["sha256"]
                    and right.axis.ms[right.start] == entry["edge_ms"]):
                after = (entry["onset_ms"] - entry["edge_ms"], 0, "")
            if (not before and left.axis.source.episode.asset.sha256 == turn["sha256"]
                    and left.axis.ms[left.end] == exit_["edge_ms"]):
                before = (0, exit_["edge_ms"] - exit_["word_ms"][0], "")
        if not before or not after:
            continue
        cross = left.axis is not right.axis
        target = 200 if before[2].endswith("?") else 320 if cross else 260
        pause = before[1] + after[0]
        outgoing = left.axis.ms[left.end] - left.axis.ms[original[i].end]
        incoming = right.axis.ms[original[i + 1].start] - right.axis.ms[right.start]
        row = {"after_segment": i + 1, "target_ms": target, "before_ms": pause - outgoing - incoming,
               "outgoing_ms": outgoing, "incoming_ms": incoming, "after_ms": pause}
        if targets and i in targets:
            row.update(targets[i])
            target = row["target_ms"]
        joins.append(row)
        end, start = left.axis.ms[left.end], right.axis.ms[right.start]
        if not transitions or outgoing or incoming or pause >= target or not cross and start - end < 1000:
            continue
        for side, index, at, direction in (
            ("outgoing_ms", i, end, 1), ("incoming_ms", i + 1, start, -1)
        ):
            ctx = points.get((cuts[index].axis.source.episode.episode_id, at))
            if turn and at in (turn["entry"]["edge_ms"], turn["exit"]["edge_ms"]) and (
                cuts[index].axis.source.episode.asset.sha256 == turn["sha256"]
            ):
                continue
            room = 440 if row.get("beat") == "peak_release" else 240
            if row.get("beat") == "address_entry":
                # Leading consonants can precede a long ASR line. Take the
                # available same-shot preroll, never time from an adjacent word.
                room = beats.ADDRESS_LEAD_MS if direction == -1 else beats.ADDRESS_RELEASE_MS
            steps[i, side] = iter(_steps(cuts[index], ctx, direction, room))

    # The renderer rounds every segment up independently to a whole output frame.
    # Leave 100 ms for muxing jitter. Never fit a longer cut by trimming another.
    frames = sum(c.frames for c in cuts)
    pending = {key: next(it, None) for key, it in steps.items()}
    while frames < limit:
        options = []
        for row in joins:
            i = row["after_segment"] - 1
            gap = row["after_ms"]
            if gap >= row["target_ms"]:
                continue
            for side, pos, edge in (("outgoing_ms", i, "end"), ("incoming_ms", i + 1, "start")):
                move = pending.get((i, side))
                if not move:
                    continue
                distance, index, natural = move
                extra = distance - row[side]
                candidate = replace(cuts[pos], **{edge: index})
                cost = candidate.frames - cuts[pos].frames
                if gap + extra <= row["target_ms"] + 40 and frames + cost <= limit:
                    # First protect a minimum audible separation everywhere. Then
                    # share scarce frames by how much of each target is fulfilled.
                    priority = gap if not targets or gap < 120 else 120 + gap / row["target_ms"]
                    if gap >= 120 and row.get("beat") == "address_entry" and side == "incoming_ms":
                        priority = 120
                    options.append(((priority, not natural, row[side], i), i, side, pos, candidate, cost,
                                    distance, row))
        if not options:
            break
        _, i, side, pos, candidate, cost, distance, row = min(options, key=lambda x: x[0])
        cuts[pos] = candidate
        frames += cost
        row["after_ms"] += distance - row[side]
        row[side] = distance
        pending[i, side] = next(steps[i, side], None)
    if not any(row["after_ms"] > row["before_ms"] for row in joins):
        return plan, joins
    return mapping(cuts, plan.candidate_id, plan.bundle_hash, plan.story), joins


def _new_action_cut(before, after, guard):
    """A new boundary inside a cited action needs fresh evidence, not an inferred shot."""
    cited = guard.required | guard.extras
    for link in guard.links:
        cited.update(link)
    for key, span in guard.evidence.items():
        if key not in cited or not key.startswith(span.episode_id + ":v") or span.end_ms - span.start_ms > 3000:
            continue
        for old, new in zip(before.render_map.segments, after.render_map.segments, strict=True):
            if new.episode_id != span.episode_id:
                continue
            if any(a != b and span.start_ms < b < span.end_ms for a, b in (
                (old.source_start_ms, new.source_start_ms), (old.source_end_ms, new.source_end_ms),
            )):
                return True
    return False


def _safe_release(cut, context, event, raw):
    """Only extend into the observed shot with a verified sound tail and no words."""
    axis = cut.axis
    release, edge = event["release_ms"], raw.source_end_ms
    if (not context or context.errors or context.ms != edge or event["edge_ms"] != edge
            or raw.source_hash != event["source_hash"] or raw.episode_id != event["episode"]
            or event["start_ms"] not in context.shot_ms
            or not event["start_ms"] < event["peak_ms"] < edge < event["sound_ms"] < release
            or release - event["sound_ms"] < 120 or not 0 < release - edge <= min(640, context.radius_ms - 80)
            or release > event["next_shot_ms"] - 80 or event["contrast_db"] < 6
            or axis.ms[cut.end] >= release or any(edge < t <= release for t in context.shot_ms)):
        return None
    lines = (*axis.utterances.values(), *axis.source.transcript.words, *context.dialogue)
    if any(t.start_ms < release and edge < t.end_ms for t in lines):
        return None
    end = axis.ms.index(release)
    return replace(cut, end=end) if axis.speech_edges(end) == (end, end) else None


def _release(plan, polished, joins, sources, contexts, events, mapping):
    if not events:
        return polished
    cuts = _cuts_from_plan(polished, sources)
    parts = plan.render_map.segments
    by_index = {r["after_segment"] - 1: r for r in joins}
    points = {(p.episode_id, p.ms): p for p in contexts}
    for event in events:
        i = event["index"]
        if event["status"] != "confirmed" or i not in by_index or not 0 <= i < len(cuts) - 1:
            continue
        raw, row = parts[i], by_index[i]
        ctx = points.get((raw.episode_id, raw.source_end_ms))
        proposed = _safe_release(cuts[i], ctx, event, raw)
        if not proposed:
            continue
        delta = proposed.length_ms - cuts[i].length_ms
        following = cuts[i + 1]
        if (following.axis is not proposed.axis or following.start <= proposed.end
                or row.get("beat") in ("address_entry", "direct_reply")):
            continue
        # Use only surplus preroll that smoothing added to this very join.
        # Never shorten the underlying story or a protected reaction.
        next_cut = following
        for tick in range(following.start + 1, following.end):
            used = following.axis.ms[tick] - following.axis.ms[following.start]
            if (used > min(delta, row["incoming_ms"]) or following.length_ms - used < 3000
                    or following.axis.ms[tick] > parts[i + 1].source_start_ms):
                break
            if following.axis.speech_edges(tick) == (tick, tick):
                next_cut = replace(following, start=tick)
        candidate = [*cuts[:i], proposed, next_cut, *cuts[i + 2:]]
        if sum(c.frames for c in candidate) > (MAX_MS - 100) * FPS // 1000:
            continue
        updated = mapping(candidate, plan.candidate_id, plan.bundle_hash, plan.story)
        spent = following.length_ms - next_cut.length_ms
        row.update(motion_release={"previous_ms": raw.source_end_ms, "release_ms": event["release_ms"],
                                   "sound_ms": event["sound_ms"], "peak_ms": event["peak_ms"]},
                   outgoing_ms=row["outgoing_ms"] + delta, incoming_ms=row["incoming_ms"] - spent,
                   after_ms=row["after_ms"] + delta - spent)
        polished, cuts = updated, candidate
    return polished


def _voice_budget(cuts, raw, records, index):
    """Return only surplus added preroll, leaving every source anchor and protected beat intact."""
    limit = (MAX_MS - 100) * FPS // 1000
    used = {}
    while sum(c.frames for c in cuts) > limit:
        options = []
        for i, row in records.items():
            if (row.get("beat") in ("address_entry", "direct_reply", "peak_release")
                    or row.get("motion_release") or row.get("voice_in") or row.get("voice_out")):
                continue
            part = cuts[i + 1]
            tick = part.start + 1
            if tick > raw[i + 1].start or part.axis.speech_edges(tick) != (tick, tick):
                continue
            shorter = replace(part, start=tick)
            amount = used.get(i, 0) + part.length_ms - shorter.length_ms
            if (shorter.length_ms < 3000 or amount > row["incoming_ms"]
                    or i != index and row["after_ms"] - amount < (240 if row.get("beat") else 180)):
                continue
            score = (i == index, row["after_ms"] - amount, part.frames - shorter.frames)
            options.append((score, i, shorter, amount))
        if not options:
            return None
        _, i, shorter, amount = max(options, key=lambda opt: opt[0])
        cuts[i + 1] = shorter
        used[i] = amount
    return used


def _preserve_voice(plan, polished, joins, sources, contexts, edges, mapping):
    """Spend spare time only on observed voice tails or verified quiet lead-ins."""
    raw = _cuts_from_plan(plan, sources)
    cuts = _cuts_from_plan(polished, sources)
    records = {r["after_segment"] - 1: r for r in joins}
    points = {(c.episode_id, c.ms): c for c in contexts}
    for event in edges:
        i, side = event["index"], event["side"]
        if i not in records or side not in ("out", "in") or not 0 <= i < len(cuts) - 1:
            continue
        row = records[i]
        if row.get("motion_release") or row.get("beat") in ("direct_reply", "address_entry"):
            continue
        if side == "out":
            index, field, direction, key = i, "end", 1, "outgoing_ms"
        else:
            index, field, direction, key = i + 1, "start", -1, "incoming_ms"
        part = plan.render_map.segments[index]
        start = raw[index].axis.ms[getattr(raw[index], field)]
        target = event["target_ms"]
        ctx = points.get((part.episode_id, start))
        left, right = cuts[i:i + 2]
        if (left.axis is not right.axis or not ctx or ctx.errors
                or event["source_hash"] != part.source_hash or event["episode"] != part.episode_id
                or event["edge_ms"] != start or not 0 < direction * (target - start) <= 640
                or any(min(target, start) <= t <= max(target, start) for t in ctx.shot_ms)):
            continue
        distance = direction * (target - start)
        extra = distance - row[key]
        gap = right.axis.ms[right.start] - left.axis.ms[left.end]
        if extra <= 0 or gap - extra < 800:
            continue
        end = next((at for ms, at, _ in _steps(raw[index], ctx, direction, distance)
                    if ms == distance), None)
        if end is None:
            continue
        trial = cuts.copy()
        trial[index] = replace(trial[index], **{field: end})
        if side == "in" and sum(c.frames for c in trial) > (MAX_MS - 100) * FPS // 1000:
            continue
        used = _voice_budget(trial, raw, records, i)
        if used is None:
            continue
        polished = mapping(trial, plan.candidate_id, plan.bundle_hash, plan.story)
        cuts = trial
        for pos, amount in used.items():
            donor = records[pos]
            donor["incoming_ms"] -= amount
            donor["after_ms"] -= amount
            donor["preroll_returned_ms"] = donor.get("preroll_returned_ms", 0) + amount
        row[key] += extra
        row["after_ms"] += extra
        row["voice_" + side] = {"from_ms": start, "to_ms": target, "additional_ms": extra}
    return polished


def refine(decision, base, sources, contexts, mainline, audit, *, pacing=False, transitions=True,
           narrative=None, tracks=(), groups=(), arc=None, addresses=(), mapping=_mapping, events=(), voice=()):
    """Adjust the winning enhanced edit only. Preserve the ranked plan on uncertainty."""
    selected = decision.selected
    plan = selected.plan
    if not decision.changed_segments or not mainline or not contexts or not plan.story:
        return decision
    audit["ranked_ms"] = plan.duration_ms
    try:
        turn = (arc or {}).get(plan.candidate_id, {}).get("turn")
        handles = (arc or {}).get(plan.candidate_id, {}).get("handles", ())
        final, joins = smooth(plan, sources, contexts, pacing=pacing, transitions=transitions, turn=turn,
                              mapping=mapping, handles=handles)
        if transitions and narrative is not None:
            try:
                targets = beats.targets(mainline, plan, narrative, tracks, groups, addresses)
                if targets:
                    adjusted, changes = smooth(plan, sources, contexts, pacing=pacing, targets=targets,
                                               turn=turn, mapping=mapping, handles=handles)
                    for old, new in zip(joins, changes, strict=True):
                        new["standard_ms"] = old["after_ms"]
                    final, joins = adjusted, changes
            except (ValueError, KeyError, TypeError, IndexError):
                audit["beats_unavailable"] = True
        if transitions and events:
            try:
                adjusted = [dict(row) for row in joins]
                final = _release(plan, final, adjusted, sources, contexts, events, mapping)
                joins = adjusted
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                audit["motion_unavailable"] = True
        if transitions and voice:
            try:
                adjusted = [dict(row) for row in joins]
                final = _preserve_voice(plan, final, adjusted, sources, contexts, voice, mapping)
                joins = adjusted
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                audit["voice_unavailable"] = True
        audit["joins"] = joins
        if final == plan:
            audit["status"] = "unchanged"
            return decision
        lost, review = mainline.guard.assess(final)
        if (lost or _new_action_cut(plan, final, mainline.guard)
                or mainline.describe(final) != mainline.describe(plan)
                or mainline.x.report(final) != mainline.x.report(plan)):
            audit["status"] = "protected"
            return decision
    except (ValueError, KeyError, IndexError, TypeError):
        audit["status"] = "unavailable"
        return decision
    audit.update(status="applied", final_ms=final.duration_ms)
    evidence = {k for j in joins if j.get("standard_ms", j["after_ms"]) != j["after_ms"]
                for k in j.get("dialogue_ids", ())}
    return decision.model_copy(update={
        "selected": selected.model_copy(update={"plan": final}),
        "review_ids": tuple(sorted(set(review).union(decision.review_ids, evidence))),
        "changed_segments": changed_segments(base.plan, final),
    })


def finish(decision, base, sources, contexts, planner, audit, **kwargs):
    """Use the enhanced map only for actual wide edits and recheck frame rounding."""
    from auto_clip.enhanced.wide import mapping, sync_handles

    raw = decision.selected.plan
    if len(raw.render_map.segments) <= 8:
        return refine(decision, base, sources, contexts, planner, audit, **kwargs)
    polished = refine(decision, base, sources, contexts, planner, audit, mapping=mapping, **kwargs)
    if polished is decision:
        return decision
    try:
        final = sync_handles(raw, polished.selected.plan, sources, audit)
        lost, _ = planner.guard.assess(final)
        if (lost or _new_action_cut(raw, final, planner.guard)
                or planner.describe(final) != planner.describe(raw)
                or planner.x.report(final) != planner.x.report(raw)):
            raise ValueError("Changed protected event")
        final.story.coverage(final.render_map.segments)
    except (ValueError, IndexError, KeyError, TypeError):
        audit.update(status="sync_rejected", final_ms=raw.duration_ms)
        return decision
    return polished.model_copy(update={
        "selected": polished.selected.model_copy(update={"plan": final}),
        "changed_segments": changed_segments(base.plan, final),
    })
