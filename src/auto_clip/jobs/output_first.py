"""Run the current multi-source policy and publish a verified MP4."""

import asyncio
import logging
import sqlite3
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from auto_clip.editing.output_first import (
    MAX_MS,
    TARGET_MS,
    EditPlan,
    compile_edits,
    extend_short_plan,
    request_edits,
    shorten_plan,
)
from auto_clip.editing.output_first_repair import repair_options
from auto_clip.jobs.budgets import BudgetExhausted, BudgetLedger
from auto_clip.jobs.cache import CacheStore, content_key, output_perception_key, output_planning_key
from auto_clip.jobs.runner import _digest, _policy, _rebind_media, _stage_payload
from auto_clip.jobs.store import StaleLeaseError
from auto_clip.media.bundle import _gather_cancel_on_error
from auto_clip.media.output_first import OutputPerception, perceive_output_episode
from auto_clip.media.prepare import SourceDurationError
from auto_clip.media.render import render_bundle_clip
from auto_clip.media.technical_review import check_bundle_technical
from auto_clip.media.timeline import MediaError, render_in_thread, sha256
from auto_clip.models import BundleRenderedClip
from auto_clip.providers.base import CallContext, ProviderError

_LOG = logging.getLogger(__name__)
_SHORT_PLAN_RENDER_RESERVE = timedelta(seconds=30)


def _analysis_deadline(job, lease):
    reserved_seconds = min(180, job.snapshot.config.execution.job_timeout_s / 2)
    return lease.deadline_at - timedelta(seconds=reserved_seconds)


@contextmanager
def _measure_step(store, lease, stage, key, *, update_progress=False):
    started = time.perf_counter()
    payload = {"timing_status": "succeeded"}
    try:
        yield payload
    except asyncio.CancelledError:
        payload["timing_status"] = "interrupted"
        raise
    except Exception:
        payload["timing_status"] = "failed"
        raise
    finally:
        payload["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
        try:
            store.record_stage_timing(lease, stage, key, payload, update_progress=update_progress)
        except StaleLeaseError:
            pass
        except sqlite3.Error:
            _LOG.warning("Unable to record duration for stage %s", stage)


def _media_exclusion(error):
    payload = {"excluded": error.code, "detail": str(error)}
    if isinstance(error, SourceDurationError):
        payload.update(
            duration_ms=error.duration_ms,
            min_duration_ms=error.min_duration_ms,
            max_duration_ms=error.max_duration_ms,
        )
    return payload


def _public_exclusion(payload):
    code = payload["excluded"]
    if code == "input_invalid":
        if "duration_ms" in payload:
            return (
                f"{code} (decoded duration {payload['duration_ms'] / 1000:.3f} s, "
                f"allowed range {payload['min_duration_ms'] // 1000}–"
                f"{payload['max_duration_ms'] // 1000} s)"
            )
        # Historical duration checkpoints predate the structured measurement.
        if payload.get("detail") == "Decoded presentation duration must be 0–300 seconds":
            return f"{code} (decoded duration outside the allowed range of 0–300 s)"
    return code


async def _collect(job, lease, store, cache, registry, recorder, policy, work):
    from auto_clip.config import resolve_profile

    snapshot = job.snapshot
    provider = resolve_profile(snapshot, "episode_understanding").provider
    prepare_slots = asyncio.Semaphore(snapshot.config.execution.max_prepare_concurrency)
    vision_slots = asyncio.Semaphore(snapshot.config.providers[provider].max_concurrency)

    async def perceive(item):
        started = time.perf_counter()
        key = await asyncio.to_thread(output_perception_key, item.asset.sha256, snapshot)
        while not await asyncio.to_thread(store.claim_episode, lease, key):
            await asyncio.sleep(0.25)
        try:
            return await perceive_claimed(item, key, started)
        finally:
            store.release_episode(lease, key)

    async def perceive_claimed(item, key, started):
        branch_results = dict.fromkeys(("asr", "vision"), False)

        def branch_key(stage, artifact):
            return content_key(stage, {"episode": key, "artifact": artifact})

        async def read_branch(stage, artifact):
            return await asyncio.to_thread(
                cache.get, stage, branch_key(stage, artifact),
                episode_asset=item.asset if stage == "output-media" else None,
            )

        async def write_branch(stage, artifact, data):
            await asyncio.to_thread(cache.put, lease, stage, branch_key(stage, artifact), data)
            if stage in {"output-asr", "output-vision"}:
                branch_results[stage.removeprefix("output-")] = True

        saved = store.get_checkpoint(job.job_id, "perception", item.episode_id)
        if saved and saved.get("excluded"):
            await asyncio.to_thread(_verify_source, item.asset, lease.deadline_at)
            return item, None, saved
        run_key = content_key("output-perception-run", {"model_key": key, "job": job.job_id})
        lookup = saved.get("cache_key", key) if saved else key
        resume_analysis = saved.get("resume_analysis") if saved else None
        cached = None
        if resume_analysis is None:
            cached = await asyncio.to_thread(cache.get, "output-perception", lookup, episode_asset=item.asset)
            if cached is None and lookup != run_key:
                cached = await asyncio.to_thread(cache.get, "output-perception", run_key, episode_asset=item.asset)
                if cached is not None:
                    lookup = run_key
        payload = {}
        branch_hits = dict.fromkeys(("prepare", "asr", "vision"), False)
        if cached is not None:
            await asyncio.to_thread(_verify_source, item.asset, lease.deadline_at)
            branch_hits.update(cached.pop("branch_results", {"asr": None, "vision": None}))
            cached["media"] = _rebind_media(cached["media"], item)
            result = OutputPerception.model_validate(cached)
            branch_hits["prepare"] = True
            maximum_ms = snapshot.config.execution.max_source_duration_s * 1000
            duration_ms = result.media.source.duration_ms
            if duration_ms > maximum_ms:
                payload = _media_exclusion(SourceDurationError(duration_ms, 0, maximum_ms))
                result = None
        else:
            try:
                if resume_analysis is not None:
                    resume_analysis = dict(resume_analysis)
                    branch_hits.update(resume_analysis.pop("branch_results", {"asr": None, "vision": None}))
                media = await read_branch("output-media", "")
                if media is not None:
                    await asyncio.to_thread(_verify_source, item.asset, lease.deadline_at)
                    media = _rebind_media(media, item)
                    maximum_ms = snapshot.config.execution.max_source_duration_s * 1000
                    if media.source.duration_ms > maximum_ms:
                        raise SourceDurationError(media.source.duration_ms, 0, maximum_ms)
                result = await perceive_output_episode(
                    item,
                    policy,
                    snapshot,
                    registry,
                    lease.deadline_at,
                    work_dir=work / "perception" / f"epoch-{lease.epoch}" / str(item.episode_index),
                    job_id=lease.job_id,
                    recorder=recorder,
                    prepare_slots=prepare_slots,
                    vision_slots=vision_slots,
                    prepare_scope=_measure_step(store, lease, "prepare", item.episode_id),
                    analysis_deadline=_analysis_deadline(job, lease),
                    saved_analysis=resume_analysis,
                    prepared_media=media,
                    read_branch=read_branch,
                    write_branch=write_branch,
                    branch_hits=branch_hits,
                )
            except ProviderError as error:
                if error.code != "content_filtered":
                    raise
                payload = {
                    "excluded": error.code,
                    "request_id": error.request_id,
                    "detail": error.provider_error_message or str(error),
                }
                result = None
            except MediaError as error:
                if error.code not in {"input_invalid", "media_failed"} or str(error).startswith(
                    "Cannot start media tool"
                ):
                    raise
                payload = _media_exclusion(error)
                result = None
        if result is not None:
            payload["warnings"] = result.diagnostics
            if not result.observations and not result.transcript:
                payload["media_only"] = True
            if cached is None:
                lookup = run_key if result.diagnostics else key
        checkpoint = {
            **_stage_payload(lookup, started, cached is not None),
            **({"resumed": True} if resume_analysis is not None else {}),
            "branch_cache_hits": branch_hits,
            **payload,
        }
        if result is not None and cached is None:
            branch_results = {
                name: branch_hits[name] if branch_hits[name] is not False else persisted
                for name, persisted in branch_results.items()
            }
            await asyncio.to_thread(
                cache.put, lease, "output-perception", lookup,
                {**result.model_dump(mode="json"), "branch_results": branch_results},
                episode_checkpoint=(item.episode_id, checkpoint),
            )
        else:
            store.checkpoint(lease, "perception", item.episode_id, checkpoint)
        return item, result, payload

    return await _gather_cancel_on_error(
        *(asyncio.create_task(perceive(item)) for item in job.bundle.episodes)
    )


def _verify_source(asset, deadline):
    try:
        same_source = asset.path.stat().st_size == asset.size_bytes and (
            sha256(asset.path, deadline) == asset.sha256
        )
    except OSError:
        same_source = False
    if not same_source:
        raise MediaError("source_identity_changed", "Bundle source changed after submission")


def _evidence_keys(sources):
    return tuple(
        content_key(
            "edit-evidence",
            {
                "episode": source.episode.episode_id,
                "bounds": source.video_presentation.model_dump(),
                "observations": [item.model_dump() for item in source.observations],
                "transcript": source.transcript.model_dump() if source.transcript else None,
            },
        )
        for source in sources
    )


async def _plans(
    job, lease, store, cache, registry, recorder, sources, policy, attempt, previous_errors=(),
    *, previous_plan: EditPlan | None = None,
):
    from auto_clip.config import resolve_profile

    started = time.perf_counter()
    stage_key = f"direct:{attempt}"
    key = output_planning_key(
        job.bundle.bundle_hash,
        _evidence_keys(sources),
        job.snapshot,
        recovery_job_id=job.job_id if attempt == 2 else None,
    )
    saved = store.get_checkpoint(job.job_id, "planning", stage_key)
    if saved and saved.get("cache_key") != key:
        saved = None
    cached = saved or cache.get("output-planning", key)
    diagnostics = {}
    if cached is None:
        role = "edit_planning"
        profile = resolve_profile(job.snapshot, role)
        deadline_at = _analysis_deadline(job, lease)
        request_failure = None
        options = []
        try:
            if datetime.now(UTC) >= deadline_at:
                raise ProviderError(
                    "Insufficient time remaining for edit planning",
                    code="job_deadline_exceeded",
                    stage=role,
                )
            async with asyncio.timeout((deadline_at - datetime.now(UTC)).total_seconds()):
                if attempt == 2 and previous_plan is None:
                    prior = store.get_checkpoint(job.job_id, "planning", "direct:1") or {}
                    options = await asyncio.to_thread(
                        repair_options, prior.get("raw_candidates", ()), sources, job.bundle.bundle_hash,
                        max_segments=policy.max_segments, max_candidates=policy.max_candidates,
                    )
                    if options:
                        diagnostics["repair_options"] = options
                result = await request_edits(
                    sources,
                    profile,
                    registry.resolve(profile, role),
                    CallContext(job.job_id, f"plan:{attempt}", deadline_at, role, recorder),
                    max_segments=policy.max_segments,
                    max_candidates=policy.max_candidates,
                    preferred_duration_ms=policy.preferred_duration_ms,
                    editing_strategy=job.editing_strategy if attempt == 1 else "original",
                    previous_errors=previous_errors,
                    previous_plan=previous_plan,
                    repair_options=options,
                )
        except TimeoutError:
            request_failure = "job_deadline_exceeded"
            plans, rejected, request_id = (), (request_failure,), None
        except ProviderError as error:
            request_failure = error.code
            plans, rejected, request_id = (), (request_failure,), error.request_id
        except BudgetExhausted:
            request_failure = "planning_budget_exhausted"
            plans, rejected, request_id = (), (request_failure,), None
        else:
            with _measure_step(store, lease, "validation", stage_key) as timing:
                plans, rejected = compile_edits(
                    result.data,
                    sources,
                    job.bundle.bundle_hash,
                    max_segments=policy.max_segments,
                    max_candidates=policy.max_candidates,
                    evidence_anchored=True,
                    repair_options=options,
                )
                if not plans:
                    timing["timing_status"] = "failed"
                candidates = result.data.get("candidates") if isinstance(result.data, dict) else None
                if (rejected or options) and isinstance(candidates, list):
                    diagnostics["raw_candidates"] = candidates[:policy.max_candidates]
            request_id = result.request_id
        data = {
            "plans": [plan.model_dump(mode="json") for plan in plans],
            "rejected": rejected,
            "request_id": request_id,
            "request_failure": request_failure,
        }
        if plans:
            if options:
                data["reviewed_repair"] = True
            cache.put(lease, "output-planning", key, data)
    else:
        data = cached
        plans = tuple(EditPlan.model_validate(plan) for plan in data["plans"])
        rejected = tuple(data["rejected"])
    if plans and not data.get("reviewed_repair") and plans[0].duration_ms < TARGET_MS:
        for index, plan in enumerate(plans):
            extended = extend_short_plan(plan, sources)
            if extended.duration_ms >= TARGET_MS:
                plans = (extended, *plans[:index], *plans[index + 1:])
                data = {
                    **data,
                    "plans": [item.model_dump(mode="json") for item in plans],
                    "dialogue_extension_ms": extended.duration_ms - plan.duration_ms,
                }
                break
    store.checkpoint(
        lease,
        "planning",
        stage_key,
        {
            **data,
            **diagnostics,
            **_stage_payload(key, started, cached is not None),
            "timing_status": "succeeded" if plans else "failed",
        },
    )
    return plans, rejected, data.get("request_failure")


async def _render(
    job, lease, store, cache, budget, selected, media, policy, work, attempt, deadline,
):
    if selected.story is None:
        raise MediaError("candidate_invalid", "Render plan has no verified story contract")
    selected.story.coverage(selected.render_map.segments)
    material = {"plan": _digest(selected), "edge": policy.max_long_edge}
    if policy.video_encoder != "libx264":
        material["video_encoder"] = policy.video_encoder
    key = content_key("output-render", material, schema_version="output-first-2")
    cached = await asyncio.to_thread(cache.get, "output-render", key)
    if cached is None:
        while not store.acquire_encode_slot(lease, job.snapshot.config.execution.max_encode_jobs):
            if datetime.now(UTC) >= deadline:
                raise MediaError("job_deadline_exceeded", "No encoding slot before render cutoff")
            await asyncio.sleep(0.2)
        try:
            budget.reserve("render", f"render:{attempt}")
            clip = await render_in_thread(
                render_bundle_clip,
                media,
                selected,
                policy,
                work / "renders" / f"epoch-{lease.epoch}",
                deadline,
                render_attempt=attempt,
                output_first=True,
            )
        finally:
            store.release_encode_slot(lease)
        if clip.video_encoder == policy.video_encoder:
            cache.put(lease, "output-render", key, clip.model_dump(mode="json"))
    else:
        clip = BundleRenderedClip.model_validate(cached).model_copy(
            update={"render_attempt": attempt}
        )
    return clip, cached is not None


async def execute_output_first(lease, store, registry, recorder):
    job = store.get(lease.job_id)
    policy = _policy(job.snapshot)
    cache = CacheStore(store, job)
    budget = BudgetLedger(store, lease)
    work = store.root / "work" / lease.job_id
    records = await _collect(job, lease, store, cache, registry, recorder, policy, work)
    sources = tuple(result.edit_source(item) for item, result, _ in records if result is not None)
    media = {item.episode_id: result.media for item, result, _ in records if result is not None}
    if len(sources) < 2:
        exclusions = ", ".join(
            f"{item.episode_id}: {_public_exclusion(payload)}"
            for item, _, payload in records if "excluded" in payload
        )
        reasons = {payload["excluded"] for _, _, payload in records if "excluded" in payload}
        code = (
            "input_invalid" if reasons <= {"input_invalid", "media_failed"} else "candidate_invalid"
        )
        raise MediaError(code, f"Fewer than two usable source episodes ({exclusions})")

    saved = store.get_checkpoint(job.job_id, "recovery", "round:1")
    action = saved["action"] if saved else None
    if sum(bool(source.observations or source.transcript) for source in sources) < 2:
        if datetime.now(UTC) >= _analysis_deadline(job, lease):
            raise MediaError(
                "job_deadline_exceeded", "Analysis deadline reached before obtaining enough model evidence"
            )
        raise MediaError(
            "candidate_invalid", "Fewer than two episodes have usable visual or dialogue evidence"
        )
    plans, rejected, request_failure = await _plans(
        job, lease, store, cache, registry, recorder, sources, policy, 1
    )
    first_choice = plans[0] if plans else None
    available_ms = sum(s.video_presentation.end_ms - s.video_presentation.start_ms for s in sources)
    can_extend = (
        first_choice is not None and first_choice.duration_ms < TARGET_MS <= available_ms
        and datetime.now(UTC) + _SHORT_PLAN_RENDER_RESERVE < lease.deadline_at
    )
    if (
        (not plans or can_extend)
        and action is None and budget.config.recovery_rounds and budget.config.planning > 1
        and datetime.now(UTC) < _analysis_deadline(job, lease)
    ):
        action = {"action": "replan"}
        if can_extend:
            action["reason"] = "short_duration"
        budget.start_recovery(action)
    if action and action["action"] == "replan":
        previous_plan = first_choice if action.get("reason") == "short_duration" else None
        if not plans or previous_plan is not None:
            revised, revision_errors, revision_failure = await _plans(
                job, lease, store, cache, registry, recorder, sources, policy, 2,
                previous_errors=rejected if plans else rejected or (
                    "No usable multi-episode plan was returned",
                ),
                previous_plan=previous_plan,
            )
            if revised and (first_choice is None or revised[0].duration_ms > first_choice.duration_ms):
                plans = revised
            if not plans:
                rejected, request_failure = revision_errors, revision_failure
    if not plans:
        if request_failure:
            store.finish_failure(lease, "processing_failed", f"Edit planning failed ({request_failure})")
            return store.get(job.job_id)
        if not rejected or rejected == ("Edit planner returned no candidates",):
            raise MediaError("candidate_invalid", "Edit planner returned no candidates")
        if rejected == ("Repair review returned no approved candidates",):
            raise MediaError("candidate_invalid", rejected[0])
        if all("repair_id" in message for message in rejected):
            raise MediaError("candidate_invalid", "Repair review returned no valid candidate ID")
        raise MediaError("candidate_invalid", "No model candidate passed edit validation")
    attempt = 1
    selected = plans[0]
    if action and action["action"] == "render":
        restored = EditPlan.model_validate(action["plan"])
        if restored.story is not None:
            selected = shorten_plan(restored, sources, MAX_MS)
        attempt = 2
    while True:
        attempt_key = str(attempt)
        deadline = lease.deadline_at
        stage = "render"
        try:
            with _measure_step(store, lease, "render", attempt_key, update_progress=True) as timing:
                if datetime.now(UTC) >= deadline:
                    raise MediaError("job_deadline_exceeded", "Render deadline reached")
                clip, timing["cache_hit"] = await _render(
                    job, lease, store, cache, budget, selected, media, policy, work, attempt, deadline,
                )
            stage = "technical"
            with _measure_step(store, lease, "technical", attempt_key, update_progress=True) as timing:
                report = await asyncio.to_thread(
                    check_bundle_technical,
                    clip,
                    selected,
                    media,
                    policy,
                    deadline,
                    output_first=True,
                )
                detail = "; ".join(defect.message for defect in report.defects)
                if report.verdict != "pass":
                    timing.update(timing_status="failed", detail=detail)
        except (MediaError, BudgetExhausted) as error:
            if isinstance(error, MediaError) and error.code not in {
                "media_failed", "candidate_invalid", "job_deadline_exceeded",
            }:
                raise
            report = None
            detail = error.code if isinstance(error, MediaError) else "render_budget_exhausted"
        if report is not None and report.verdict == "pass":
            break
        may_retry_model_cut = (
            action is None and budget.config.recovery_rounds and budget.config.renders > 1
            and datetime.now(UTC) < deadline
        )
        next_plan = plans[1] if may_retry_model_cut and len(plans) > 1 else None
        if may_retry_model_cut and report is not None:
            decoded_end = max(
                report.video_presentation.end_ms,
                report.audio_presentation.end_ms if report.audio_presentation else 0,
            )
            if decoded_end > MAX_MS:
                cap = min(selected.duration_ms - 34, MAX_MS - (decoded_end - MAX_MS) - 34)
                try:
                    next_plan = shorten_plan(selected, sources, cap)
                except ValueError:
                    detail += ". Cannot shorten while preserving the selected story"
        if next_plan is None:
            raise MediaError("media_failed", f"Model candidate failed {stage}: {detail}")
        action = {"action": "render", "plan": next_plan.model_dump(mode="json")}
        budget.start_recovery(action)
        selected, attempt = next_plan, 2

    store.publish_success(lease, clip, report, statistics=store.statistics(job.job_id))
    return store.get(job.job_id)
