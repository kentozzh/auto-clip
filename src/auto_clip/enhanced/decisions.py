"""Optional cross-episode edit advice, converted to real, compiler-checked alternatives."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from auto_clip.config import resolve_profile
from auto_clip.editing.output_first import _planning_evidence, compile_edits
from auto_clip.editing.output_first_story import MAX_VISUAL_STORY_ANCHOR_MS, story_evidence
from auto_clip.enhanced.contracts import Candidate, Intent
from auto_clip.enhanced.duration import Bounds, budget_for
from auto_clip.enhanced.story import local_intent, parse_intent
from auto_clip.jobs.budgets import BudgetExhausted
from auto_clip.jobs.output_first import _analysis_deadline
from auto_clip.providers.base import CallContext, ModelRequest, ProviderError

_PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "enhanced_decision.md"


def prompt_text():
    contract = json.dumps(Intent.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    return _PROMPT.read_text(encoding="utf-8") + "\nTarget JSON schema:\n" + contract


def valid_anchors(anchors, ids):
    return all(ref in ids for a in anchors for ref in (a.first, a.last, a.setup) if ref)


async def request_intent(log, registry, recorder, sources, scenes, base, policy, *, audit=None):
    """No video uploads. Persist the reply before parsing it, including on resume."""
    local = local_intent(sources, base)
    if not scenes:
        return local, "missing_scenes"
    job, lease = log.job, log.lease
    episodes = [_planning_evidence(s) for s in sources]
    ids = {key for episode in episodes for key in episode["cut_bounds"]}
    request = ModelRequest(
        role="edit_planning", prompt=prompt_text(),
        payload={
            "episodes": episodes,
            "scenes": [scene.model_dump(mode="json") for scene in scenes],
            "baseline": [a.model_dump(exclude_none=True) for a in base.anchors]
            if valid_anchors(base.anchors, ids) else [],
            "actual_plan_ms": base.plan.duration_ms,
            "duration_budget": budget_for(base.plan),
            "max_segments": policy.max_segments, "preferred_duration_ms": policy.preferred_duration_ms,
        },
        # A strict whole-object check would discard good edits when one optional
        # list overflows. The model sees the strict schema in the prompt. Only
        # this optional channel defers all member checks to parse_intent.
        output_schema={"type": "object"},
    )
    key = log.key("intent", request.model_dump(mode="json"))
    saved = log.read("intent", key)
    if saved is None:
        end = min(_analysis_deadline(job, lease), datetime.now(UTC) + timedelta(seconds=60))
        seconds = (end - datetime.now(UTC)).total_seconds()
        if seconds <= 0:
            return local, "time_reserve"
        profile = resolve_profile(job.snapshot, request.role)
        try:
            async with asyncio.timeout(seconds):
                result = await registry.resolve(profile, request.role).generate(
                    request, profile, CallContext(job.job_id, "enhance:1", end, request.role, recorder),
                )
            saved = {"reply": result.model_dump(mode="json")}
        except (ProviderError, TimeoutError, BudgetExhausted, ValueError, OSError) as error:
            saved = {"failure": getattr(error, "code", type(error).__name__)}
        log.save("intent", key, saved)
    if "failure" in saved:
        return local, saved["failure"]
    try:
        advised = parse_intent(saved["reply"]["data"], sources, audit=audit)
    except (TypeError, KeyError, ValueError):
        return local, "invalid_advice"
    if not any((advised.links, advised.required, advised.highlights, advised.redundant,
                advised.opening, advised.ending, advised.candidates)):
        return local, "empty_advice"
    return advised, "model"


def compile_option(anchors, sources, bundle_hash, policy, name):
    raw = {"segments": [anchor.model_dump(exclude_none=True) for anchor in anchors]}
    plans, _ = compile_edits(
        {"candidates": [raw]}, sources, bundle_hash,
        max_segments=policy.max_segments, max_candidates=1, evidence_anchored=True,
    )
    if not plans:
        return None
    return plans[0].model_copy(update={"candidate_id": name})


def _options(base, intent, sources, bounds, budget):
    """Complete proposals first. A cited opening/ending can also stand on its own."""
    for proposal in intent.candidates:
        yield "proposal", proposal.segments
        if bounds.estimate(proposal.segments) > budget["maximum_ms"]:
            for option in bounds.reduced(proposal.segments, intent, budget["minimum_ms"]):
                yield "remove_optional", option
    for option in bounds.additions(base, intent, sources):
        yield "required_dialogue", option
    if not base.anchors:
        return
    anchors = list(base.anchors)
    evidence = story_evidence(sources, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS)
    for pos, field, ref in ((0, "first", intent.opening), (-1, "last", intent.ending)):
        old = getattr(anchors[pos], field)
        if ref in evidence and old in evidence and evidence[ref].episode_id == evidence[old].episode_id:
            anchors[pos] = anchors[pos].model_copy(update={field: ref})
    if tuple(anchors) != base.anchors and valid_anchors(anchors, bounds.cuts):
        yield "edges", tuple(anchors)


def build_candidates(originals, intent, sources, policy, *, audit=None, exchanges=None, mainline=None):
    base = originals[0]
    if policy.max_candidates == 1:
        return (base,)
    pool = [base]
    budget = budget_for(base.plan)
    bounds = exchanges.bounds if exchanges else Bounds(sources)
    attempts = []
    if audit is not None:
        audit.update(budget, attempts=attempts)

    def options():
        local = iter(())
        if mainline:
            search = {}
            if audit is not None:
                audit["mainline"] = search
            for alternative in mainline.propose(base, policy, search):
                yield alternative
                if attempts[-1]["result"] == "accepted":
                    break
        if exchanges:
            details = {}
            if audit is not None:
                audit["coverage"] = details
            local = exchanges.proposals(base, policy, details)
            if first := next(local, None):
                yield first
        yield from _options(base, intent, sources, bounds, budget)
        yield from local

    for index, (method, anchors) in enumerate(options(), 1):
        if index > 24:
            break
        row = {"method": method, "estimated_ms": bounds.estimate(anchors),
               "anchors": [a.model_dump(exclude_none=True) for a in anchors]}
        attempts.append(row)
        if len(anchors) > policy.max_segments:
            row["result"] = "segment_limit"
            continue
        if row["estimated_ms"] > budget["maximum_ms"]:
            row["result"] = "over_budget"
            continue
        prefix = "story" if method == "mainline" else "enhanced"
        plan = compile_option(anchors, sources, base.plan.bundle_hash, policy, f"{prefix}-{index}")
        if not plan:
            row["result"] = "compile_failed"
            continue
        if method == "mainline" and mainline.guard.assess(plan)[0]:
            row["result"] = "lost_protected"
            continue
        row["compiled_ms"] = plan.duration_ms
        if not budget["minimum_ms"] <= plan.duration_ms <= budget["maximum_ms"]:
            row["result"] = "duration"
            continue
        if any(plan.render_map == item.plan.render_map for item in pool):
            row["result"] = "duplicate"
            continue
        row.update(result="accepted", candidate_id=plan.candidate_id)
        pool.append(Candidate(plan=plan, anchors=anchors, origin="enhanced", round_no=base.round_no))
        if len(pool) >= policy.max_candidates:
            break
    ids = story_evidence(sources, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS)
    for candidate in originals[1:]:
        if (not valid_anchors(candidate.anchors, ids)
                or not budget["minimum_ms"] <= candidate.plan.duration_ms <= budget["maximum_ms"]):
            continue
        if len(pool) >= policy.max_candidates:
            break
        if not any(candidate.plan.render_map == item.plan.render_map for item in pool):
            pool.append(candidate)
    return tuple(pool)
