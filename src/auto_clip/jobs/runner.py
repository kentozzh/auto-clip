"""Resumable, budgeted v2 bundle processing and gated publication."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from auto_clip.config import ConfigSnapshot, ModelProfile, ModelRole, resolve_profile
from auto_clip.editing.recovery import choose_bundle_recovery
from auto_clip.editing.understand import EvidenceError
from auto_clip.jobs.budgets import BudgetExhausted, BudgetLedger
from auto_clip.jobs.cache import (
    CacheStore,
    content_key,
    link_key,
    perception_key,
    planning_key,
    render_key,
    review_key,
)
from auto_clip.jobs.perception_cleanup import reclaim_perception
from auto_clip.jobs.store import (
    ENHANCED_PIPELINE,
    OUTPUT_FIRST_PIPELINE,
    JobLease,
    JobRecord,
    JobStore,
    StaleLeaseError,
)
from auto_clip.media.bundle import _gather_cancel_on_error, prepare_episode
from auto_clip.media.timeline import MediaError, media_cancel_scope, render_in_thread
from auto_clip.models import (
    BundleCandidateBatch,
    BundleClipPolicy,
    BundleEvidence,
    BundleQualityReport,
    BundleRecoveryAction,
    BundleRecoveryOptions,
    BundleRenderedClip,
    BundleSourceSegment,
    BundleValidatedPlan,
    EpisodeEvidence,
    EpisodeEvidenceItem,
    InputEpisode,
    PreparedMedia,
    StoryGraph,
    TechnicalReport,
)
from auto_clip.providers.base import CallContext, CallEvent, ProviderError
from auto_clip.providers.registry import ProviderRegistry, ProviderRegistryPool


class StoreRecorder:
    def __init__(self, store: JobStore, lease: JobLease):
        self.store = store
        self.lease = lease

    async def record(self, event: CallEvent) -> None:
        self.store.record_call_event(self.lease, event)


class _MeteredBackend:
    def __init__(self, backend: Any, role: ModelRole, budget: BudgetLedger, max_attempts: int):
        self.backend = backend
        self.role = role
        self.budget = budget
        self.max_attempts = max_attempts

    async def _call(self, method: str, arg: Any, profile: ModelProfile, context: CallContext):
        kind = {
            "episode_understanding": "understanding",
            "edit_planning": "planning",
            "clip_review": "review",
        }.get(self.role, self.role)
        if self.role == "edit_planning" and context.logical_call_id == "enhance:1":
            kind = "enhancement"
        self.budget.reserve(kind, context.logical_call_id)
        # If timeline validation discarded a local ASR result, allow one
        # replacement on verified audio within the same logical call.
        max_attempts = self.max_attempts + int(
            self.role == "asr" and context.replaces_unverified_audio
        )
        if kind == "enhancement":
            max_attempts = 1  # Optional. A timeout must never repeat a billed request.
        while True:
            attempt = self.budget.next_transport_attempt(
                context.logical_call_id, max_attempts=max_attempts
            )
            try:
                return await getattr(self.backend, method)(
                    arg, profile, replace(context, attempt_no=attempt)
                )
            except ProviderError as error:
                if not error.retryable or attempt >= max_attempts:
                    raise
                delay = error.retry_after_s if error.retry_after_s is not None else 1.0
                if datetime.now(UTC).timestamp() + delay >= context.deadline_at.timestamp():
                    raise ProviderError(
                        "Retry would exceed task deadline",
                        code="job_deadline_exceeded",
                        stage=self.role,
                    ) from None
                await asyncio.sleep(delay)

    async def generate(self, request, profile, context):
        return await self._call("generate", request, profile, context)

    async def transcribe(self, audio, profile, context):
        return await self._call("transcribe", audio, profile, context)


class _MeteredRegistry:
    def __init__(self, registry: ProviderRegistry, snapshot: ConfigSnapshot, budget: BudgetLedger):
        self.registry = registry
        self.snapshot = snapshot
        self.budget = budget

    def resolve(self, profile: ModelProfile, role: ModelRole):
        backend = self.registry.resolve(profile, role)
        connection = self.snapshot.config.providers[profile.provider]
        return _MeteredBackend(backend, role, self.budget, 1 + connection.max_retries)


class RealBundleOps:
    async def perceive(self, item, snapshot, registry, deadline_at, work_dir, job_id, recorder):
        policy = _policy(snapshot)
        return await prepare_episode(
            item,
            policy,
            snapshot,
            registry,
            deadline_at,
            work_dir=work_dir,
            job_id=job_id,
            recorder=recorder,
        )

    async def link(self, evidence, registry, snapshot, context):
        from auto_clip.editing.link import link_story

        profile = resolve_profile(snapshot, "arc_linking")
        return await link_story(
            evidence, registry.resolve(profile, "arc_linking"), profile, context,
            policy=_policy(snapshot),
        )

    async def plan(self, evidence, graph, policy, registry, snapshot, context, repair=None):
        from auto_clip.editing.planning import propose_bundle_candidates

        profile = resolve_profile(snapshot, "edit_planning")
        return await propose_bundle_candidates(
            evidence,
            graph,
            policy,
            registry.resolve(profile, "edit_planning"),
            profile,
            context,
            repair=repair,
        )

    def validate(self, batch, evidence, graph, policy):
        from auto_clip.editing.validation import validate_bundle_candidates

        return validate_bundle_candidates(batch, evidence, graph, policy)

    def render(self, media_by_episode, plan, policy, output_dir, deadline_at, evidence, attempt):
        from auto_clip.media.render import render_bundle_clip

        return render_bundle_clip(
            media_by_episode,
            plan,
            policy,
            output_dir,
            deadline_at,
            render_attempt=attempt,
        )

    def technical(self, clip, plan, media_by_episode, policy, deadline_at):
        from auto_clip.media.technical_review import check_bundle_technical

        return check_bundle_technical(clip, plan, media_by_episode, policy, deadline_at)

    async def review(self, clip, technical, policy, registry, snapshot, context):
        from auto_clip.editing.review import review_bundle_clip

        profile = resolve_profile(snapshot, "clip_review")
        return await review_bundle_clip(
            clip,
            technical,
            policy,
            registry.resolve(profile, "clip_review"),
            profile,
            context,
        )


def _policy(snapshot: ConfigSnapshot) -> BundleClipPolicy:
    output = snapshot.config.output
    return BundleClipPolicy(
        min_duration_ms=output.min_duration_ms,
        max_duration_ms=output.max_duration_ms,
        preferred_duration_ms=output.preferred_duration_ms,
        max_candidates=output.max_candidates,
        max_segments=output.max_segments,
        max_long_edge=output.max_long_edge,
        subtitle_mode=output.subtitle_mode,
        video_encoder=output.video_encoder,
    )


def _digest(value) -> str:
    return hashlib.sha256(value.model_dump_json().encode("utf-8")).hexdigest()


def _stage_payload(key: str, started: float, hit: bool) -> dict:
    return {
        "cache_key": key,
        "elapsed_ms": max(0, int((time.perf_counter() - started) * 1000)),
        "cache_hit": hit,
    }


def _rebind_media(data: dict, episode: InputEpisode) -> PreparedMedia:
    copy = {**data, "source": {**data["source"], **episode.asset.model_dump(mode="json")}}
    return PreparedMedia.model_validate(copy)


def _repair_ranges(candidate, evidence: BundleEvidence) -> tuple[BundleSourceSegment, ...]:
    by_id = {item.episode.episode_id: item.evidence for item in evidence.items}
    ranges = []
    for segment in candidate.segments:
        source = by_id[segment.episode_id]
        shots = source.boundaries.shots
        touched = [
            n
            for n, shot in enumerate(shots)
            if shot.start_ms < segment.end_ms and segment.start_ms < shot.end_ms
        ]
        if touched:
            first = max(0, touched[0] - 1)
            last = min(len(shots) - 1, touched[-1] + 1)
            start, end = shots[first].start_ms, shots[last].end_ms
        else:
            start, end = segment.start_ms, segment.end_ms
        ranges.append(
            BundleSourceSegment(
                episode_id=segment.episode_id,
                source_hash=segment.source_hash,
                start_ms=min(start, segment.start_ms),
                end_ms=max(end, segment.end_ms),
                evidence_ids=segment.evidence_ids,
            )
        )
    return tuple(ranges)


async def _heartbeat(
    store: JobStore, lease: JobLease, cancel: threading.Event, owner: asyncio.Task
) -> None:
    while True:
        await asyncio.sleep(15)
        if datetime.now(UTC) >= lease.deadline_at:
            return
        try:
            store.heartbeat(lease)
        except BaseException:
            cancel.set()
            owner.cancel()
            raise


async def _execute(
    lease: JobLease,
    store: JobStore,
    ops: Any,
    registry: _MeteredRegistry,
    recorder: StoreRecorder,
) -> JobRecord:
    job = store.get(lease.job_id)
    snapshot = job.snapshot
    policy = _policy(snapshot)
    budget = BudgetLedger(store, lease)
    cache = CacheStore(store, job)
    work = store.root / "work" / lease.job_id
    work.mkdir(parents=True, exist_ok=True)
    deadline = lease.deadline_at
    semaphore = asyncio.Semaphore(
        min(
            len(job.bundle.episodes),
            snapshot.config.providers[
                resolve_profile(snapshot, "episode_understanding").provider
            ].max_concurrency,
        )
    )

    async def perceive(item: InputEpisode):
        started = time.perf_counter()
        # Local weights can be hundreds of MB; hashing must not stall lease heartbeats.
        key = await asyncio.to_thread(perception_key, item.asset.sha256, snapshot)
        cached = cache.get("perception", key)
        hit = cached is not None
        if cached is None:
            async with semaphore:
                media, result = await ops.perceive(
                    item,
                    snapshot,
                    registry,
                    deadline,
                    work / "perception" / f"epoch-{lease.epoch}"
                    / f"{item.episode_index:04d}-{item.asset.sha256[:12]}",
                    lease.job_id,
                    recorder,
                )
            episode_evidence = (
                result.evidence if isinstance(result, EpisodeEvidenceItem) else result
            )
            if episode_evidence.source_hash != item.asset.sha256:
                raise MediaError("input_invalid", "Perception returned another source hash")
            cached = {
                "media": media.model_dump(mode="json"),
                "evidence": episode_evidence.model_dump(mode="json"),
            }
            cache.put(lease, "perception", key, cached)
        media = _rebind_media(cached["media"], item)
        episode_evidence = EpisodeEvidence.model_validate(cached["evidence"])
        if (
            media.source.sha256 != item.asset.sha256
            or episode_evidence.source_hash != item.asset.sha256
        ):
            raise MediaError("input_invalid", "Cached perception differs from source")
        store.checkpoint(lease, "perception", item.episode_id, _stage_payload(key, started, hit))
        return key, media, EpisodeEvidenceItem(episode=item, evidence=episode_evidence)

    perceived = await _gather_cancel_on_error(
        *(asyncio.create_task(perceive(item)) for item in job.bundle.episodes)
    )
    episode_keys = tuple(entry[0] for entry in perceived)
    media_by_episode = {item.episode.episode_id: media for _, media, item in perceived}
    evidence = BundleEvidence(bundle=job.bundle, items=tuple(item for _, _, item in perceived))

    started = time.perf_counter()
    key = link_key(job.bundle.bundle_hash, episode_keys, snapshot)
    cached = cache.get("link", key)
    hit = cached is not None
    if cached is None:
        budget.reserve("arc_linking", "link")
        graph = await ops.link(
            evidence,
            registry,
            snapshot,
            CallContext(lease.job_id, "link", deadline, "arc_linking", recorder),
        )
        cached = graph.model_dump(mode="json")
        cache.put(lease, "link", key, cached)
    graph = StoryGraph.model_validate(cached)
    if graph.bundle_hash != job.bundle.bundle_hash:
        raise ValueError("cached story graph belongs to another bundle")
    store.checkpoint(lease, "link", "global", _stage_payload(key, started, hit))

    started = time.perf_counter()
    plan_cache_key = planning_key(key, snapshot)
    cached = cache.get("planning", plan_cache_key)
    hit = cached is not None
    if cached is None:
        budget.reserve("planning", "plan:1")
        batch = await ops.plan(
            evidence,
            graph,
            policy,
            registry,
            snapshot,
            CallContext(lease.job_id, "plan:1", deadline, "edit_planning", recorder),
        )
        cached = batch.model_dump(mode="json")
        cache.put(lease, "planning", plan_cache_key, cached)
    batch = BundleCandidateBatch.model_validate(cached)
    store.checkpoint(lease, "planning", "initial", _stage_payload(plan_cache_key, started, hit))
    started = time.perf_counter()
    validated = ops.validate(batch, evidence, graph, policy)
    store.checkpoint(lease, "validation", "initial", _stage_payload(plan_cache_key, started, False))
    if not validated.valid:
        store.finish_failure(lease, "no_suitable_clip", "No candidate passed local validation")
        return store.get(lease.job_id)
    candidates = {candidate.candidate_id: candidate for candidate in batch.candidates}
    selected: BundleValidatedPlan = validated.valid[0]

    async def apply_recovery(action: BundleRecoveryAction) -> BundleValidatedPlan | None:
        if action.action == "next_candidate":
            return next(
                plan for plan in validated.valid if plan.candidate_id == action.candidate_id
            )
        if action.action != "repair" or action.repair is None:
            raise ValueError("checkpoint has no recoverable route")
        started = time.perf_counter()
        repair_key = planning_key(key, snapshot, repair_key=_digest(action.repair))
        cached = cache.get("planning", repair_key)
        hit = cached is not None
        if cached is None:
            budget.reserve("planning", "plan:2")
            repaired = await ops.plan(
                evidence,
                graph,
                policy,
                registry,
                snapshot,
                CallContext(lease.job_id, "plan:2", deadline, "edit_planning", recorder),
                repair=action.repair,
            )
            cached = repaired.model_dump(mode="json")
            cache.put(lease, "planning", repair_key, cached)
        repaired = BundleCandidateBatch.model_validate(cached)
        store.checkpoint(lease, "planning", "repair", _stage_payload(repair_key, started, hit))
        started = time.perf_counter()
        changed = ops.validate(repaired, evidence, graph, policy)
        store.checkpoint(lease, "validation", "repair", _stage_payload(repair_key, started, False))
        if not changed.valid:
            return None
        chosen = changed.valid[0]
        candidates[chosen.candidate_id] = next(
            candidate
            for candidate in repaired.candidates
            if candidate.candidate_id == chosen.candidate_id
        )
        return chosen

    saved_recovery = store.get_checkpoint(lease.job_id, "recovery", "round:1")
    if saved_recovery is not None:
        selected = await apply_recovery(
            BundleRecoveryAction.model_validate(saved_recovery["action"])
        )
        if selected is None:
            store.finish_failure(lease, "no_suitable_clip", "Targeted repair did not validate")
            return store.get(lease.job_id)

    for attempt in (2,) if saved_recovery is not None else (1, 2):
        started = time.perf_counter()
        clip_key = render_key(_digest(selected), snapshot)
        cached = cache.get("render", clip_key)
        hit = cached is not None
        if cached is None:
            while not store.acquire_encode_slot(lease, snapshot.config.execution.max_encode_jobs):
                if datetime.now(UTC) >= deadline:
                    raise MediaError("job_deadline_exceeded", "Encoding wait exceeded job deadline")
                await asyncio.sleep(0.2)
            try:
                budget.reserve("render", f"render:{attempt}")
                clip = await render_in_thread(
                    ops.render,
                    media_by_episode,
                    selected,
                    policy,
                    work / "renders" / f"epoch-{lease.epoch}",
                    deadline,
                    evidence,
                    attempt,
                )
            finally:
                store.release_encode_slot(lease)
            cached = clip.model_dump(mode="json")
            if clip.video_encoder == policy.video_encoder:
                cache.put(lease, "render", clip_key, cached)
        clip = BundleRenderedClip.model_validate(cached).model_copy(
            update={"render_attempt": attempt}
        )
        if clip.bundle_hash != job.bundle.bundle_hash or clip.render_map != selected.render_map:
            raise ValueError("cached render differs from validated plan")
        store.checkpoint(lease, "render", str(attempt), _stage_payload(clip_key, started, hit))

        started = time.perf_counter()
        tech_key = content_key(
            "technical",
            {"clip": clip.media.sha256, "plan": _digest(selected), "checker_version": "2.2"},
        )
        cached = cache.get("technical", tech_key)
        hit = cached is not None
        if cached is None:
            technical = await asyncio.to_thread(
                ops.technical, clip, selected, media_by_episode, policy, deadline
            )
            cached = technical.model_dump(mode="json")
            cache.put(lease, "technical", tech_key, cached)
        technical = TechnicalReport.model_validate(cached)
        store.checkpoint(lease, "technical", str(attempt), _stage_payload(tech_key, started, hit))
        if technical.verdict != "pass":
            remaining = [
                plan for plan in validated.valid if plan.candidate_id != selected.candidate_id
            ]
            recovery_budget = budget.remaining_recovery()
            if (
                attempt == 2
                or not remaining
                or recovery_budget.remaining_renders == 0
                or recovery_budget.remaining_review_calls == 0
                or recovery_budget.remaining_recovery_rounds == 0
            ):
                store.finish_failure(
                    lease, "no_suitable_clip", "No candidate passed technical review"
                )
                return store.get(lease.job_id)
            action = BundleRecoveryAction(
                action="next_candidate",
                reason="Try next candidate after technical failure",
                candidate_id=remaining[0].candidate_id,
            )
            budget.start_recovery(action.model_dump(mode="json"))
            selected = await apply_recovery(action)
            continue

        started = time.perf_counter()
        quality_key = review_key(
            clip.media.sha256,
            snapshot,
            bundle_hash=clip.bundle_hash,
            candidate_id=clip.candidate_id,
            edit_map_hash=_digest(clip.render_map),
        )
        cached = cache.get("review", quality_key)
        hit = cached is not None
        if cached is None:
            budget.reserve("review", f"review:{attempt}")
            quality = await ops.review(
                clip,
                technical,
                policy,
                registry,
                snapshot,
                CallContext(lease.job_id, f"review:{attempt}", deadline, "clip_review", recorder),
            )
            cached = quality.model_dump(mode="json")
            cache.put(lease, "review", quality_key, cached)
        quality = BundleQualityReport.model_validate(cached)
        if quality.bundle_hash != clip.bundle_hash or quality.candidate_id != clip.candidate_id:
            raise ValueError("cached semantic review differs from rendered clip")
        store.checkpoint(lease, "review", str(attempt), _stage_payload(quality_key, started, hit))
        if quality.verdict == "pass":
            store.publish_success(
                lease, clip, technical, quality, statistics=store.statistics(lease.job_id)
            )
            return store.get(lease.job_id)
        current_candidate = candidates[selected.candidate_id].model_copy(
            update={"segments": selected.segments}
        )
        options = BundleRecoveryOptions(
            clip=clip,
            current_candidate=current_candidate,
            alternatives=tuple(
                candidates[plan.candidate_id]
                for plan in validated.valid
                if plan.candidate_id != selected.candidate_id
            ),
            allowed_source_ranges=_repair_ranges(current_candidate, evidence),
        )
        action = choose_bundle_recovery(quality, options, budget.remaining_recovery())
        if action.action == "stop":
            store.finish_failure(lease, "no_suitable_clip", action.reason)
            return store.get(lease.job_id)
        budget.start_recovery(action.model_dump(mode="json"))
        selected = await apply_recovery(action)
        if selected is None:
            store.finish_failure(lease, "no_suitable_clip", "Targeted repair did not validate")
            return store.get(lease.job_id)
    store.finish_failure(lease, "no_suitable_clip", "Second candidate failed review")
    return store.get(lease.job_id)


async def run_job(
    job_id: str,
    store: JobStore,
    *,
    ops: Any | None = None,
    registry_factory: Callable[[ConfigSnapshot], ProviderRegistry] = ProviderRegistry,
    worker_id: str = "worker",
    lease: JobLease | None = None,
    registry_pool: ProviderRegistryPool | None = None,
) -> JobRecord:
    """Resume a preclaimed job or acquire a lease for a direct invocation."""
    if lease is not None and lease.job_id != job_id:
        raise ValueError("lease belongs to a different job")
    job = store.get(job_id)
    if lease is None:
        lease = store.claim(worker_id, job_id=job_id)
    if lease is None:
        return store.get(job_id)
    pool = registry_pool or ProviderRegistryPool(registry_factory)
    async with pool.use(job.snapshot) as underlying:
        return await _run_claimed_job(job, lease, store, underlying, ops)


async def _run_claimed_job(
    job: JobRecord, lease: JobLease, store: JobStore, underlying: ProviderRegistry, ops: Any | None,
) -> JobRecord:
    job_id = job.job_id
    budget = BudgetLedger(store, lease)
    registry = _MeteredRegistry(underlying, job.snapshot, budget)
    recorder = StoreRecorder(store, lease)
    cancel = threading.Event()
    owner = asyncio.current_task()
    heartbeat = asyncio.create_task(_heartbeat(store, lease, cancel, owner))
    try:
        try:
            with media_cancel_scope(cancel):
                remaining = max(0.0, (lease.deadline_at - datetime.now(UTC)).total_seconds())
                async with asyncio.timeout(remaining):
                    if job.pipeline == ENHANCED_PIPELINE:
                        from auto_clip.jobs.enhanced import execute_enhanced

                        return await execute_enhanced(lease, store, registry, recorder)
                    if job.pipeline == OUTPUT_FIRST_PIPELINE:
                        from auto_clip.jobs.output_first import execute_output_first

                        return await execute_output_first(lease, store, registry, recorder)
                    if job.pipeline == "legacy":
                        return await _execute(lease, store, ops or RealBundleOps(), registry, recorder)
                    raise ValueError("unsupported job pipeline")
        except TimeoutError:
            cancel.set()
            store.finish_failure(lease, "processing_failed", "job_deadline_exceeded")
            return store.get(job_id)
        except asyncio.CancelledError:
            if cancel.is_set():
                return store.get(job_id)
            raise
        except (MediaError, ProviderError, EvidenceError, BudgetExhausted, ValueError) as error:
            code = getattr(error, "code", None)
            bad_uploaded_media = (
                isinstance(error, MediaError)
                and code == "media_failed"
                and store.get(job_id).current_stage in {"starting", "perception"}
                and not str(error).startswith("Cannot start media tool")
            )
            status = (
                "rejected_input"
                if code in {"input_invalid", "source_identity_changed"} or bad_uploaded_media
                else ("no_suitable_clip" if code == "candidate_invalid" else "processing_failed")
            )
            store.finish_failure(lease, status, str(error))
            return store.get(job_id)
        except OSError as error:
            store.finish_failure(lease, "processing_failed", str(error))
            return store.get(job_id)
    except StaleLeaseError:
        # A pause can fence this worker even while it is recording a failure.
        cancel.set()
        current = store.get(job_id)
        if current.status == "running" and current.epoch == lease.epoch and (
            current.deadline_at <= datetime.now(UTC)
        ):
            store.claim(lease.worker_id, job_id=job_id, max_active=job.snapshot.config.execution.max_active_jobs)
            return store.get(job_id)
        return current
    finally:
        interrupted = cancel.is_set()
        cancel.set()
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        if interrupted and job.batch_id:
            await asyncio.to_thread(reclaim_perception, store, job.batch_id)
