"""Opt-in, evidence-aware editing. The normal output-first runner is independent."""

import asyncio
from datetime import UTC, datetime, timedelta

from auto_clip.enhanced import action_events, semantic_edit, state_edit, thread_edit, voice_tail
from auto_clip.enhanced.allocation import allocate
from auto_clip.enhanced.arc import balance
from auto_clip.enhanced.boundaries import inspect_cuts
from auto_clip.enhanced.contracts import Decision, Intent
from auto_clip.enhanced.decisions import build_candidates, prompt_text, request_intent
from auto_clip.enhanced.dialogue import collect_dialogue
from auto_clip.enhanced.exchanges import Exchanges
from auto_clip.enhanced.identities import Identities, continuity
from auto_clip.enhanced.localization import confirmed_ids, locate
from auto_clip.enhanced.mainline import Mainline
from auto_clip.enhanced.multimodal import Evidence
from auto_clip.enhanced.narrative import narrate
from auto_clip.enhanced.pacing import pace, restored_ids, review_restored
from auto_clip.enhanced.peaks import detect
from auto_clip.enhanced.ranking import CRITERIA, criteria_for, select_best
from auto_clip.enhanced.repair import inspect_candidates
from auto_clip.enhanced.scenes import build_scenes
from auto_clip.enhanced.story import local_intent
from auto_clip.enhanced.timing import audit_timing
from auto_clip.enhanced.transitions import finish
from auto_clip.enhanced.wide import load_decision
from auto_clip.jobs.cache import CacheStore
from auto_clip.jobs.enhanced_delivery import deliver
from auto_clip.jobs.enhanced_planning import baseline
from auto_clip.jobs.enhanced_state import Journal
from auto_clip.jobs.output_first import (
    _analysis_deadline,
    _collect,
    _evidence_keys,
    _measure_step,
    _public_exclusion,
)
from auto_clip.jobs.runner import _policy
from auto_clip.jobs.store import StaleLeaseError
from auto_clip.media.timeline import MediaError


def _dump(items):
    return [item.model_dump(mode="json") for item in items]


def _optional(error):
    if isinstance(error, StaleLeaseError) or (
        isinstance(error, MediaError) and error.code in {"input_invalid", "source_identity_changed"}
    ):
        raise error
    return type(error).__name__


async def _review(log, registry, recorder, cache, sources, originals, policy):
    job, store, lease = log.job, log.store, log.lease
    base = originals[0]
    key = log.key("selection", ["bridge-v2", _evidence_keys(sources), _dump(originals),
                                CRITERIA, Mainline.criteria, prompt_text()])
    saved = log.read("selection", key)
    if saved:
        return load_decision(saved["decision"]), saved["summary"]
    deadline = _analysis_deadline(job, lease)
    route = store.get_checkpoint(job.job_id, "recovery", "round:1")
    budget = job.snapshot.config.budgets
    skip = ""
    if route and route["action"]["action"] == "base_recovery":
        skip = "base_recovery"
    elif budget.renders < 2 or policy.max_candidates < 2:
        skip = "budget"
    elif datetime.now(UTC) >= deadline:
        skip = "time_reserve"

    warnings = {}
    advice_audit = {}
    generation = {}
    timing = {}
    localization, confirmed = {}, ()
    exchanges = None
    mainline = None
    identities = None
    evidence = None
    dialogue, scenes, contexts = (), (), ()
    with _measure_step(store, lease, "scene_analysis", "1", update_progress=True):
        try:
            dialogue = await asyncio.to_thread(
                collect_dialogue, sources, cache=cache, lease=lease,
                deadline_at=min(deadline, datetime.now(UTC) + timedelta(seconds=10)),
            )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            warnings["dialogue"] = _optional(error)
        try:
            sources, timing = audit_timing(sources, dialogue)
            if not skip:
                try:
                    localization = await asyncio.to_thread(
                        locate, sources, dialogue, cache=cache, lease=lease,
                        deadline_at=min(deadline, datetime.now(UTC) + timedelta(seconds=50)),
                    )
                    confirmed = confirmed_ids(localization)
                except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                    warnings["localization"] = _optional(error)
            scenes = build_scenes(sources, dialogue, confirmed)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            warnings["scenes"] = _optional(error)
            skip = "missing_scenes"
    with _measure_step(store, lease, "enhancement", "1", update_progress=True):
        try:
            if skip:
                intent, mode = local_intent(sources, base), skip
            else:
                intent, mode = await request_intent(
                    log, registry, recorder, sources, scenes, base, policy, audit=advice_audit,
                )
            if not skip:
                exchanges = Exchanges(sources, intent, confirmed)
                mainline = Mainline(sources, base, exchanges)
                identities = Identities(mainline, confirmed)
            options = (base,) if skip else build_candidates(
                originals, intent, sources, policy, audit=generation, exchanges=exchanges,
                mainline=mainline,
            )
            if mainline:
                options = pace(options, sources, policy, mainline, generation.setdefault("pacing", {}))
                options = narrate(options, sources, policy, mainline,
                                  generation.setdefault("narrative", {}), generation["pacing"])
                options = await asyncio.to_thread(
                    balance, options, sources, policy, mainline, generation["narrative"],
                    generation.setdefault("arc", {}), deadline=min(deadline, datetime.now(UTC) + timedelta(seconds=12)),
                )
                try:
                    evidence = Evidence(mainline, sources, localization)
                    generation["multimodal"] = evidence.describe()
                except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
                    evidence = None
                    warnings["multimodal"] = _optional(exc)
                options = await asyncio.to_thread(
                    allocate, options, sources, policy, mainline, generation, dynamic=evidence is not None,
                    evidence=evidence,
                )
                if evidence:
                    options = await asyncio.to_thread(
                        state_edit.restore, options, sources, policy, mainline, generation, evidence,
                    )
                    options = await asyncio.to_thread(
                        thread_edit.reconnect, options, sources, policy, mainline, generation, evidence,
                        deadline=min(deadline, datetime.now(UTC) + timedelta(seconds=12)),
                    )
                    options = semantic_edit.restore(options, sources, policy, mainline, generation)
        except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
            warnings["advice"] = _optional(error)
            intent, mode, options = Intent(), "invalid_advice", (base,)
            skip = mode

    with _measure_step(store, lease, "cut_review", "1", update_progress=True):
        try:
            # Include proposed new edges in the probe. The second pass uses the
            # same contexts for both sides, including the corrected cut.
            tentative = options
            if not skip:
                tentative, initial, _ = inspect_candidates(options, sources, intent, (), policy,
                                                           arc=generation.get("arc"))
                try:
                    first = select_best(tentative, initial, sources, intent, confirmed=confirmed,
                                        exchanges=exchanges, mainline=mainline, identities=identities)
                    contexts = await asyncio.to_thread(
                        inspect_cuts, sources, tuple(c.plan for c in tentative), dialogue,
                        deadline_at=min(deadline, datetime.now(UTC) + timedelta(seconds=45)),
                        cache=cache, lease=lease, priority=first.selected.plan,
                    )
                except (OSError, ValueError, RuntimeError) as error:
                    warnings["boundaries"] = _optional(error)
            review_policy = policy.model_copy(update={"max_candidates": 1}) if skip else policy
            pool, findings, changes = inspect_candidates(
                options, sources, intent, contexts, review_policy, arc=generation.get("arc"),
            )
            decision = select_best(pool, findings, sources, intent, contexts,
                                   confirmed=confirmed, exchanges=exchanges, mainline=mainline,
                                   identities=identities)
            if mainline:
                generation["story_by_candidate"] = {
                    c.plan.candidate_id: mainline.describe(c.plan) for c in pool
                }
                decision = review_restored(decision, generation["pacing"])
                decision = review_restored(decision, generation["narrative"])
                decision = review_restored(decision, generation["arc"])
                decision = review_restored(decision, generation["allocation"])
                decision = review_restored(decision, generation.get("state_edit", {}))
                decision = review_restored(decision, generation.get("threads", {}))
                decision = review_restored(decision, generation.get("semantic_edit", {}))
                decision = continuity(decision, identities, generation.setdefault("identity", {}))
                decision = await asyncio.to_thread(
                    detect, decision, sources, mainline, generation.setdefault("peaks", {}),
                    deadline=min(deadline, datetime.now(UTC) + timedelta(seconds=12)),
                )
                if evidence:
                    groups = [dict(g) for g in generation["peaks"].get("groups", ())]
                    try:
                        revised = {}
                        decision = evidence.review(decision, mainline, groups, revised)
                        generation["multimodal"].update(revised)
                        generation["peaks"]["groups"] = groups
                    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
                        warnings["fusion"] = _optional(exc)
                motion = generation["motion"] = {}
                if decision.changed_segments and datetime.now(UTC) < deadline:
                    try:
                        motion.update(await asyncio.to_thread(
                            action_events.locate, decision.selected.plan, sources, mainline,
                            generation["peaks"].get("groups", ()),
                            min(deadline, datetime.now(UTC) + timedelta(seconds=14)),
                        ))
                    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
                        warnings["motion"] = _optional(exc)
                voice = generation["voice"] = {}
                if decision.changed_segments and datetime.now(UTC) < deadline:
                    try:
                        voice.update(await asyncio.to_thread(
                            voice_tail.measure, decision.selected.plan, sources, contexts,
                            min(deadline, datetime.now(UTC) + timedelta(seconds=10)), generation["arc"],
                        ))
                    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
                        warnings["voice"] = _optional(exc)
                decision = finish(decision, base, sources, contexts, mainline,
                                  generation.setdefault("transitions", {}), pacing=True,
                                  narrative=generation["narrative"], tracks=generation["identity"].get("tracks", ()),
                                  groups=generation["peaks"].get("groups", ()), arc=generation["arc"],
                                  events=motion.get("edges", ()),
                                  voice=voice.get("edges", ()),
                                  addresses=generation["identity"].get("address_entries", ()))
                decision = action_events.bind(decision, motion, generation["transitions"])
            if exchanges:
                coverage = mainline.x if mainline else exchanges
                generation["coverage_by_candidate"] = {
                    c.plan.candidate_id: coverage.report(c.plan) for c in pool
                }
        except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
            warnings["review"] = _optional(error)
            pool, findings, changes = (base,), {}, []
            decision = Decision(selected=base, reason="review_failed", scores={})
            skip = "review_failed"
    summary = {
        "mode": mode, "reason": decision.reason, "fallback_reason": skip,
        "excluded_visual_count": sum(len(r["excluded"]) for r in timing.values()),
        "confirmed_dialogue_count": len(confirmed),
        "blocked_count": len(decision.blocked),
        "scene_count": len(scenes), "candidate_count": len(pool), "repair_count": len(changes),
        "issue_count": sum(i.confirmed for i in findings.get(base.plan.candidate_id, ())),
        "subtitle_sources": sorted({s for line in dialogue for s in line.sources}
                                   | {r["origin"] for r in localization.values()
                                      if r["status"] == "confirmed"}
                                   | {c.origin for c in contexts if c.origin != "unknown"}),
    }
    selected_story = generation.get("story_by_candidate", {}).get(decision.selected.plan.candidate_id)
    if selected_story and decision.changed_segments:
        transitions = generation["transitions"]
        narrative = generation["narrative"].get(decision.selected.plan.candidate_id.removesuffix("-fix"), {})
        extra = generation.get("state_edit", {}).get(decision.selected.plan.candidate_id.removesuffix("-fix"), {})
        ops = [*narrative.get("operations", ()), *extra.get("operations", ())]
        for stage in ("threads", "semantic_edit"):
            record = generation.get(stage, {}).get(decision.selected.plan.candidate_id.removesuffix("-fix"), {})
            ops.extend(record.get("operations", ()))
        added = {key for op in ops for key in op["added"]}
        completed = generation["arc"].get(decision.selected.plan.candidate_id, {}).get("operations", ())
        added.update(key for op in completed for key in op["added"])
        allocated = generation["allocation"].get(decision.selected.plan.candidate_id.removesuffix("-fix"), {})
        if allocated.get("superseded"):
            retained = {k for op in allocated["operations"] if op["kind"] == "retained"
                        for k in op["dialogue_ids"]}
            completed = [op for op in allocated["superseded"].get("operations", ())
                         if set(op["added"]) <= retained]
        added.update(k for op in allocated.get("operations", ()) for k in op["added"])
        state_count = sum(op["kind"].startswith("state_") for op in ops)
        summary["story"] = {
            "complete_chains": sum(not chain["missing"] for chain in selected_story["chains"]),
            "chain_count": len(selected_story["chains"]),
            "supported_ending": bool(selected_story["ending"]["score"]),
            "adjusted_joins": sum(
                j["after_ms"] > j["before_ms"] for j in transitions.get("joins", ())
            ) if transitions.get("status") == "applied" else 0,
            "restored_lines": len(restored_ids(decision, generation["pacing"]) | added),
            "semantic_bridges": len(ops) - state_count,
            "completed_scenes": len(completed),
            "identity_tracks": len(generation["identity"].get("tracks", ())),
            "peak_groups": sum(g["sound_supported"] for g in generation["peaks"].get("groups", ())),
            "multimodal_peaks": len(generation.get("multimodal", {}).get("peaks", ())),
            "motion_windows": len(decision.motion),
            "motion_releases": sum(cue.kind == "impact" for cue in decision.motion),
            "voice_joins": sum(
                "voice_out" in j or "voice_in" in j for j in transitions.get("joins", ())
            ) if transitions.get("status") == "applied" else 0,
            "explained_reactions": sum(not row["missing"] for row in
                                       generation.get("multimodal", {}).get("retained_dependencies", ())),
            "state_bridges": state_count,
            "climax_joins": sum(
                "beat" in j and j["standard_ms"] != j["after_ms"] for j in transitions.get("joins", ())
            ) if transitions.get("status") == "applied" else 0,
        }
    log.save("selection", key, {
        "baseline_round": base.round_no, "baseline_repair": base.repair_id,
        "generation": generation,
        "localization": localization,
        "decision": decision.model_dump(mode="json"), "criteria": list(criteria_for(mainline, identities)),
        "intent": intent.model_dump(mode="json"), "mode": mode, "changes": changes,
        "dialogue": _dump(dialogue), "scenes": _dump(scenes), "contexts": _dump(contexts),
        "candidates": _dump(pool), "findings": {k: _dump(v) for k, v in findings.items()},
        "warnings": warnings, "timing": timing, "advice_audit": advice_audit, "summary": summary,
    })
    return decision, summary


async def execute_enhanced(lease, store, registry, recorder):
    log = Journal(store, lease)
    job = log.job
    policy = _policy(job.snapshot)
    cache = CacheStore(store, job)
    work = store.root / "work" / job.job_id
    records = await _collect(job, lease, store, cache, registry, recorder, policy, work)
    sources = tuple(r.edit_source(item) for item, r, _ in records if r is not None)
    media = {item.episode_id: r.media for item, r, _ in records if r is not None}
    if len(sources) < 2:
        reasons = {row["excluded"] for _, _, row in records if "excluded" in row}
        excluded = ", ".join(_public_exclusion(row) for _, _, row in records if "excluded" in row)
        code = "input_invalid" if reasons <= {"input_invalid", "media_failed"} else "candidate_invalid"
        raise MediaError(code, f"Fewer than two usable sources ({excluded})")
    if sum(bool(s.observations or s.transcript) for s in sources) < 2:
        raise MediaError("candidate_invalid", "Fewer than two episodes with usable evidence")
    log.save("episodes", log.key("episodes", _evidence_keys(sources)), {
        item.episode_id: {"sha256": item.asset.sha256, **r.model_dump(mode="json", exclude={"media"})}
        for item, r, _ in records if r is not None
    })
    originals = await baseline(log, registry, recorder, sources, policy)
    decision, summary = await _review(log, registry, recorder, cache, sources, originals, policy)
    return await deliver(log, originals, decision, summary, sources, media, policy, work)
