"""Persistent bundle job behavior across fresh store instances."""

from datetime import UTC, datetime, timedelta
from io import BytesIO

import pytest

from auto_clip.config import freeze_config, load_config

NOW = datetime(2026, 11, 17, 0, 0, tzinfo=UTC)


def snapshot(config_data, write_config, credentials):
    config_data["config_version"] = 2
    config_data["roles"]["arc_linking"] = "video_default"
    return freeze_config(load_config(write_config(config_data), credentials))


def uploads(first=b"first", second=b"second", reverse=False):
    from auto_clip.jobs.store import EpisodeUpload

    values = [("ep-1", 1, first), ("ep-2", 2, second)]
    if reverse:
        values = [("ep-2", 1, second), ("ep-1", 2, first)]
    return tuple(
        EpisodeUpload(
            episode_id=episode_id,
            episode_index=index,
            original_name=f"client-{index}.mp4",
            stream=BytesIO(data),
        )
        for episode_id, index, data in values
    )


def test_claim_respects_active_and_queued_jobs_frozen_limits(
    tmp_path, config_data, write_config, credentials,
):
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    config_data["execution"] = {"max_active_jobs": 2}
    wide = snapshot(config_data, write_config, credentials)
    config_data["execution"]["max_active_jobs"] = 1
    narrow = snapshot(config_data, write_config, credentials)
    first = store.submit_uploads(uploads(), wide)
    exclusive = store.submit_uploads(uploads(), narrow)
    config_data["execution"] = {"max_active_jobs": 2, "max_encode_jobs": 2}
    parallel_encode = snapshot(config_data, write_config, credentials)
    second = store.submit_uploads(uploads(), parallel_encode)
    other = JobStore(tmp_path)
    one = store.claim("first")
    assert one.job_id == first
    assert other.claim("second", job_id=exclusive) is None
    two = other.claim("second")
    assert two.job_id == second
    assert store.acquire_encode_slot(one, 1)
    assert not other.acquire_encode_slot(two, 2)
    store.release_encode_slot(one)
    assert other.acquire_encode_slot(two, 2)
    store.finish_failure(one, "no_suitable_clip", "test")
    other.finish_failure(two, "no_suitable_clip", "test")
    assert store.claim("exclusive").job_id == exclusive
    store.submit_uploads(uploads(), wide, force=True)
    assert other.claim("second") is None


def test_deadline_reclaims_only_the_expired_submissions_perception(
    tmp_path, config_data, write_config, credentials,
):
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    expired = store.submit_uploads(uploads(), snap, now=NOW)
    lease = store.claim("worker", job_id=expired, now=NOW)
    store.cache_put(lease, "output-perception", "episode", {"result": 1}, now=NOW)
    store.cache_put(lease, "output-planning", "plan", {"result": 2}, now=NOW)
    perception = tmp_path / "work" / expired / "perception"
    perception.mkdir(parents=True)
    (perception / "proxy.mp4").write_bytes(b"proxy")
    render = perception.parent / "renders" / "epoch-1" / "candidate.mp4"
    render.parent.mkdir(parents=True)
    render.write_bytes(b"expired output")
    after_deadline = lease.deadline_at + timedelta(seconds=1)
    fresh = store.submit_uploads(uploads(), snap, now=after_deadline, force=True)
    assert store.claim("worker", job_id=fresh, now=after_deadline).job_id == fresh
    assert store.get(expired).status == "processing_failed"
    assert not perception.exists()
    assert not render.exists()
    # A worker already executing outside SQLite may finish after the expiry sweep.
    render.parent.mkdir(parents=True)
    render.write_bytes(b"late output")
    JobStore(tmp_path)
    assert not render.exists()
    assert store.cache_get("output-perception", "episode", scope=expired) is None
    assert store.cache_get("output-planning", "plan") == {"result": 2}


def test_submit_is_idempotent_for_ordered_sources_and_snapshot(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.jobs.store import JobStore

    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    first = store.submit_uploads(uploads(), snap, now=NOW)
    assert store.submit_uploads(uploads(), snap, now=NOW) == first
    changed = store.submit_uploads(uploads(second=b"changed"), snap, now=NOW)
    reordered = store.submit_uploads(uploads(reverse=True), snap, now=NOW)
    assert len({first, changed, reordered}) == 3
    changed_config = snap.config.model_copy(
        update={"execution": snap.config.execution.model_copy(update={"job_timeout_s": 1200})}
    )
    from auto_clip.config import freeze_config

    changed_snapshot = freeze_config(changed_config)
    assert store.submit_uploads(uploads(), changed_snapshot, now=NOW) != first
    assert store.submit_uploads(uploads(), snap, now=NOW, force=True) != first
    job = store.get(first)
    assert job.bundle.bundle_hash != store.get(changed).bundle.bundle_hash
    assert job.bundle.bundle_hash != store.get(reordered).bundle.bundle_hash
    assert all(
        item.asset.path.parent == tmp_path / "inputs" / job.bundle.bundle_hash
        for item in job.bundle.episodes
    )
    assert all(
        item.asset.path.read_bytes() in {b"first", b"second"} for item in job.bundle.episodes
    )


def test_forced_upload_reuses_originals_when_client_changes_extension(
    tmp_path, config_data, write_config, credentials
):
    from dataclasses import replace

    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    config = snapshot(config_data, write_config, credentials)
    original = store.get(store.submit_uploads(uploads(), config))
    renamed = tuple(replace(ep, original_name=f"episode-{ep.episode_index}.mov") for ep in uploads())
    repeated = store.get(store.submit_uploads(renamed, config, force=True))
    assert original.job_id != repeated.job_id
    for old, new in zip(original.bundle.episodes, repeated.bundle.episodes, strict=True):
        assert new.asset.original_name.endswith(".mov")
        assert new.asset.path.samefile(old.asset.path)


@pytest.mark.parametrize("series", [False, True], ids=["single-window", "whole-series"])
def test_submissions_keep_historical_fallback_only_in_history(
    tmp_path, config_data, write_config, credentials, series,
):
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    submit = store.submit_series if series else store.submit_uploads
    old_id = submit(uploads(), snap)
    old_job = store.list_jobs()[0].job_id
    with store._db() as db:
        db.execute(
            """UPDATE jobs SET status='succeeded', manifest_json='{"delivery_mode":"local_fallback"}'
               WHERE job_id=?""",
            (old_job,),
        )
    current_id = submit(uploads(), snap)
    assert current_id != old_id
    assert submit(uploads(), snap) == current_id
    assert store.get(old_job).manifest["delivery_mode"] == "local_fallback"


def test_repeated_submission_preserves_a_paused_batch_with_historical_deliveries(
    tmp_path, config_data, write_config, credentials,
):
    from auto_clip.jobs.store import EpisodeUpload, JobStore

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)

    def submit():
        third = EpisodeUpload("ep-3", 3, "third.mp4", BytesIO(b"third"))
        return store.submit_series((*uploads(), third), snap)

    batch_id = submit()
    finished = store.pending_job_ids()[0]
    with store._db() as db:
        db.execute(
            """UPDATE jobs SET status='succeeded', manifest_json='{"delivery_mode":"local_fallback"}'
               WHERE job_id=?""",
            (finished,),
        )
    assert store.pause_batch(batch_id) == 2
    assert submit() == batch_id
    assert store.pending_job_ids() == ()


def test_oversize_stream_leaves_no_job_or_usable_partial_bundle(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.jobs.store import JobStore, UploadLimits

    store = JobStore(tmp_path, upload_limits=UploadLimits(per_file_bytes=5, total_bytes=8))
    with pytest.raises(ValueError, match="size"):
        store.submit_uploads(
            uploads(first=b"123456", second=b"12"),
            snapshot(config_data, write_config, credentials),
            now=NOW,
        )
    assert store.list_jobs() == ()
    assert not list((tmp_path / "inputs").glob("*"))


def test_stale_lease_cannot_checkpoint_or_publish_after_takeover(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.jobs.store import JobStore, StaleLeaseError

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(
        uploads(), snapshot(config_data, write_config, credentials), now=NOW
    )
    first = store.claim("worker-a", now=NOW, lease_seconds=60)
    assert first.job_id == job_id and first.epoch == 1
    store.checkpoint(first, "perception", "ep-1", {"done": True}, now=NOW)
    assert store.claim("worker-b", now=NOW + timedelta(seconds=59), lease_seconds=60) is None
    second = JobStore(tmp_path).claim("worker-b", now=NOW + timedelta(seconds=61), lease_seconds=60)
    assert second.epoch == 2
    assert JobStore(tmp_path).get_checkpoint(job_id, "perception", "ep-1") == {"done": True}
    with pytest.raises(StaleLeaseError):
        store.checkpoint(first, "planning", "v2", {"bad": True}, now=NOW + timedelta(seconds=61))
    with pytest.raises(StaleLeaseError):
        store.finish_failure(first, "processing_failed", "stale", now=NOW + timedelta(seconds=61))
    assert store.get(job_id).status == "running"
    store.finish_failure(
        second, "processing_failed", "provider failed", now=NOW + timedelta(seconds=61)
    )
    assert store.get(job_id).status == "processing_failed"


def test_fixed_deadline_survives_restart_and_expired_job_is_terminal(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(
        uploads(), snapshot(config_data, write_config, credentials), now=NOW
    )
    original = store.get(job_id).deadline_at
    assert original == NOW + timedelta(seconds=1800)
    lease = store.claim("worker-a", now=NOW + timedelta(seconds=100), lease_seconds=60)
    assert lease.deadline_at == original
    reopened = JobStore(tmp_path)
    assert reopened.get(job_id).deadline_at == original
    assert reopened.claim("worker-b", now=original + timedelta(seconds=1)) is None
    assert reopened.get(job_id).status == "processing_failed"


def test_current_worker_can_record_deadline_failure_without_releasing_stale_lease(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(
        uploads(), snapshot(config_data, write_config, credentials), now=NOW
    )
    lease = store.claim("worker", now=NOW + timedelta(seconds=1799), lease_seconds=60)
    store.finish_failure(
        lease,
        "processing_failed",
        "job_deadline_exceeded",
        now=NOW + timedelta(seconds=1801),
    )
    assert store.get(job_id).status == "processing_failed"


def test_current_worker_can_record_provider_failure_event_after_deadline(
    tmp_path, config_data, write_config, credentials, monkeypatch
):
    import asyncio

    import auto_clip.jobs.store as store_module
    from auto_clip.jobs.runner import StoreRecorder
    from auto_clip.jobs.store import JobStore
    from auto_clip.providers.base import CallEvent

    store = JobStore(tmp_path)
    store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials), now=NOW)
    lease = store.claim("worker", now=NOW + timedelta(seconds=1799), lease_seconds=60)
    monkeypatch.setattr(store_module, "_now", lambda _: NOW + timedelta(seconds=1801))
    event = CallEvent(
        logical_call_id="link",
        attempt_no=1,
        event_type="failed",
        phase="generate",
        at=NOW + timedelta(seconds=1801),
        elapsed_ms=1,
    )
    asyncio.run(StoreRecorder(store, lease).record(event))
    store.finish_failure(
        lease, "processing_failed", "job_deadline_exceeded", now=NOW + timedelta(seconds=1801)
    )
    assert store.get(lease.job_id).status == "processing_failed"


def test_runner_times_out_current_job_and_persists_failure(
    tmp_path, config_data, write_config, credentials
):
    import asyncio

    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore

    class SlowOps(FakeOps):
        async def perceive(self, *args):
            await asyncio.sleep(0.2)
            return await super().perceive(*args)

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials), pipeline="legacy")
    with store._db() as db:
        db.execute(
            "UPDATE jobs SET deadline_at=? WHERE job_id=?",
            ((datetime.now(UTC) + timedelta(milliseconds=70)).isoformat(), job_id),
        )
    result = asyncio.run(run_job(job_id, store, ops=SlowOps()))
    assert result.status == "processing_failed"
    assert result.reason == "job_deadline_exceeded"


def test_budget_reservations_are_durable_and_bounded(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.jobs.budgets import BudgetExhausted, BudgetLedger
    from auto_clip.jobs.store import JobStore

    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    store.submit_uploads(uploads(), snap, now=NOW)
    lease = store.claim("worker", now=NOW)
    budget = BudgetLedger(store, lease)
    assert budget.reserve("asr", "ep-1:asr", now=NOW) == 1
    assert budget.reserve("asr", "ep-1:asr", now=NOW) == 1
    assert budget.reserve("asr", "ep-2:asr", now=NOW) == 2
    with pytest.raises(BudgetExhausted):
        budget.reserve("asr", "ep-3:asr", now=NOW)
    assert budget.reserve("planning", "plan:1", now=NOW) == 1
    assert budget.reserve("planning", "plan:2", now=NOW) == 2
    with pytest.raises(BudgetExhausted):
        budget.reserve("planning", "plan:3", now=NOW)
    assert budget.reserve("render", "render:1", now=NOW) == 1
    assert BudgetLedger(JobStore(tmp_path), lease).used("render") == 1
    assert budget.next_transport_attempt("ep-1:asr", now=NOW) == 1
    assert budget.next_transport_attempt("ep-1:asr", now=NOW) == 2
    with pytest.raises(BudgetExhausted):
        budget.next_transport_attempt("ep-1:asr", now=NOW)


class FakeOps:
    def __init__(self, *, review_verdict="pass", crash_once=False, technical_verdict="pass"):
        self.review_verdict = review_verdict
        self.crash_once = crash_once
        self.technical_verdict = technical_verdict
        self.calls = []

    async def perceive(self, item, snapshot, registry, deadline_at, work_dir, job_id, recorder):
        from auto_clip.models import MediaRef, MediaStream, PreparedMedia, SourceAsset
        from tests.unit.test_bundle_planning import _episode

        self.calls.append(("perceive", item.episode_id))
        evidence = _episode(item.episode_index, item.asset.sha256).evidence
        source = SourceAsset(
            **item.asset.model_dump(),
            streams=(
                MediaStream(
                    stream_index=0,
                    kind="video",
                    codec="h264",
                    time_base={"numerator": 1, "denominator": 1000},
                    width=160,
                    height=90,
                ),
            ),
            duration_ms=90_000,
        )
        media = PreparedMedia(
            source=source,
            timeline=evidence.timeline,
            audio=None,
            proxy=MediaRef(
                path=item.asset.path, sha256=item.asset.sha256, mime_type="video/mp4", kind="video"
            ),
        )
        return media, evidence

    async def link(self, evidence, registry, snapshot, context):
        from auto_clip.models import StoryGraph

        self.calls.append(("link", evidence.bundle.bundle_hash))
        return StoryGraph(bundle_hash=evidence.bundle.bundle_hash)

    async def plan(self, evidence, graph, policy, registry, snapshot, context, repair=None):
        from auto_clip.models import BundleCandidateBatch, BundleClipCandidate

        self.calls.append(("plan", "repair" if repair else "initial"))
        candidate = BundleClipCandidate.model_validate(
            {
                "candidate_id": "first",
                "arc_id": "arc",
                "bundle_hash": evidence.bundle.bundle_hash,
                "segments": [
                    {
                        "episode_id": entry.episode.episode_id,
                        "source_hash": entry.episode.asset.sha256,
                        "start_ms": 0,
                        "end_ms": 65_000,
                        "evidence_ids": ["event-1"],
                    }
                    for entry in evidence.items
                ],
                "quality": {
                    "scores": {
                        name: 2
                        for name in (
                            "opening_hook",
                            "comprehensibility",
                            "conflict_progression",
                            "highlight",
                            "ending_suspense",
                            "continuity",
                        )
                    }
                },
                "rank": 1,
                "ranking_reason": "Coherent cut",
            }
        )
        return BundleCandidateBatch(candidates=(candidate,))

    def validate(self, batch, evidence, graph, policy):
        from auto_clip.models import (
            BundleRenderMap,
            BundleRenderSegment,
            BundleValidatedPlan,
            BundleValidationBatch,
        )

        self.calls.append(("validate", len(batch.candidates)))
        candidate = batch.candidates[0]
        cursor = 0
        mapped = []
        for segment in candidate.segments:
            index = next(
                entry.episode.episode_index
                for entry in evidence.items
                if entry.episode.episode_id == segment.episode_id
            )
            mapped.append(
                BundleRenderSegment(
                    episode_id=segment.episode_id,
                    episode_index=index,
                    source_hash=segment.source_hash,
                    source_start_ms=0,
                    source_end_ms=65_000,
                    source_start_pts={"numerator": 0, "denominator": 1},
                    source_end_pts={"numerator": 65_000, "denominator": 1},
                    source_time_base={"numerator": 1, "denominator": 1000},
                    output_start_ms=cursor,
                    output_end_ms=cursor + 65_000,
                )
            )
            cursor += 65_000
        plan = BundleValidatedPlan(
            candidate_id=candidate.candidate_id,
            bundle_hash=candidate.bundle_hash,
            segments=candidate.segments,
            render_map=BundleRenderMap(segments=tuple(mapped)),
        )
        return BundleValidationBatch(valid=(plan,))

    def render(self, media_by_episode, plan, policy, output_dir, deadline_at, evidence, attempt):
        import hashlib

        from auto_clip.models import BundleRenderedClip, MediaRef

        self.calls.append(("render", attempt))
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"attempt-{attempt}.mp4"
        path.write_bytes(b"fake output " + plan.bundle_hash.encode())
        return BundleRenderedClip(
            candidate_id=plan.candidate_id,
            bundle_hash=plan.bundle_hash,
            media=MediaRef(
                path=path,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                mime_type="video/mp4",
                kind="video",
            ),
            render_map=plan.render_map,
            duration_ms=130_000,
            render_attempt=attempt,
        )

    def technical(self, clip, plan, media_by_episode, policy, deadline_at):
        from auto_clip.models import MsInterval, TechnicalReport

        self.calls.append(("technical", clip.render_attempt))
        return TechnicalReport(
            verdict=self.technical_verdict,
            checks=(),
            video_presentation=MsInterval(start_ms=0, end_ms=130_000),
            audio_presentation=MsInterval(start_ms=0, end_ms=130_000),
        )

    async def review(self, clip, technical, policy, registry, snapshot, context):
        from auto_clip.models import BundleQualityReport
        from tests.unit.test_bundle_review_recovery import response

        self.calls.append(("review", clip.render_attempt))
        if self.crash_once:
            self.crash_once = False
            raise KeyboardInterrupt("injected crash after staged render")
        data = response()
        defects = []
        if self.review_verdict != "pass":
            defects = [
                {
                    "code": "candidate_invalid",
                    "stage": "clip_review",
                    "message": "No unresolved ending",
                    "category": "narrative_direction",
                }
            ]
        return BundleQualityReport(
            candidate_id=clip.candidate_id,
            bundle_hash=clip.bundle_hash,
            verdict=self.review_verdict,
            scores=data["scores"],
            evidence=data["evidence"],
            checks=data["checks"],
            defects=tuple(defects),
        )


def test_runner_publishes_only_after_both_checks_pass(
    tmp_path, config_data, write_config, credentials
):
    import asyncio

    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    job_id = store.submit_uploads(uploads(), snap, pipeline="legacy")
    ops = FakeOps()
    result = asyncio.run(run_job(job_id, store, ops=ops))
    assert result.status == "succeeded" and result.manifest is not None
    assert result.manifest["schema_version"] == "2"
    assert not (tmp_path / "deliveries" / job_id).exists()
    assert result.manifest["clip_hash"] is not None
    assert result.manifest["statistics"]["render_attempts"] == 1
    assert {entry["stage"].split(":")[0] for entry in result.manifest["statistics"]["stages"]} >= {
        "perception",
        "link",
        "planning",
        "render",
        "technical",
        "review",
    }
    assert [name for name, _ in ops.calls] == [
        "perceive",
        "perceive",
        "link",
        "plan",
        "validate",
        "render",
        "technical",
        "review",
    ]
    delivery = store.artifact_path(job_id, "clip.mp4")
    exported, = store.finished_root.glob("*/*.mp4")
    assert delivery.read_bytes().startswith(b"fake output")
    assert delivery == exported
    assert not list((tmp_path / "work" / job_id / "renders").rglob("*.mp4"))
    assert list(exported.parent.iterdir()) == [exported]
    exported.write_bytes(b"user edit")
    with pytest.raises(FileNotFoundError):
        store.artifact_path(job_id, "clip.mp4")
    assert list(store.export_finished()) == []
    assert exported.read_bytes() == b"user edit"
    exported.unlink()
    assert list(store.export_finished()) == []
    assert not exported.exists()


def test_delivery_staging_checks_hash_and_isolates_user_edits(tmp_path):
    import hashlib

    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    source = tmp_path / "work" / "test-job" / "renders" / "clip.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"validated render")
    with pytest.raises(ValueError, match="hash differs"):
        store._copy_checked(source, tmp_path / "invalid.mp4", "0" * 64)
    target = tmp_path / "copied.mp4"
    expected = hashlib.sha256(b"validated render").hexdigest()
    assert store._copy_checked(source, target, expected) == (expected, len(b"validated render"))
    assert target.read_bytes() == b"validated render"
    assert not source.samefile(target)


@pytest.mark.parametrize(
    "technical,quality,expected",
    [
        ("fail", "pass", "no_suitable_clip"),
        ("pass", "fail", "no_suitable_clip"),
    ],
)
def test_failed_checks_never_publish_clip(
    tmp_path, config_data, write_config, credentials, technical, quality, expected
):
    import asyncio

    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials), pipeline="legacy")
    ops = FakeOps(review_verdict=quality, technical_verdict=technical)
    result = asyncio.run(run_job(job_id, store, ops=ops))
    assert result.status == expected and result.manifest is None
    assert not list((tmp_path / "work" / job_id / "renders").rglob("*.mp4"))
    with pytest.raises(FileNotFoundError):
        store.artifact_path(job_id, "clip.mp4")
    if technical == "fail":
        assert not any(name == "review" for name, _ in ops.calls)


def test_failed_review_can_recover_after_frame_alignment(
    tmp_path, config_data, write_config, credentials,
):
    import asyncio

    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore
    from auto_clip.models import Rational

    class AlignedOps(FakeOps):
        def validate(self, batch, evidence, graph, policy):
            validated = super().validate(batch, evidence, graph, policy)
            plan = validated.valid[0]
            first = plan.segments[0].model_copy(update={"start_ms": 1, "end_ms": 65001})
            mapped = plan.render_map.segments[0].model_copy(update={
                "source_start_ms": 1, "source_end_ms": 65001,
                "source_start_pts": Rational(numerator=1, denominator=1),
                "source_end_pts": Rational(numerator=65001, denominator=1),
            })
            plan = plan.model_copy(update={
                "segments": (first, *plan.segments[1:]),
                "render_map": plan.render_map.model_copy(update={
                    "segments": (mapped, *plan.render_map.segments[1:]),
                }),
            })
            return validated.model_copy(update={"valid": (plan,)})

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials), pipeline="legacy")
    result = asyncio.run(run_job(job_id, store, ops=AlignedOps(review_verdict="fail")))
    assert result.status == "no_suitable_clip"
    assert result.reason == "No eligible repair or alternative candidate remains"


@pytest.mark.parametrize("crash_before_publish", [False, True])
def test_failed_first_review_switches_candidate_and_publishes_second(
    tmp_path, config_data, write_config, credentials, monkeypatch, crash_before_publish
):
    import asyncio
    import hashlib

    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore
    from auto_clip.models import BundleCandidateBatch, BundleValidationBatch

    class TwoCandidates(FakeOps):
        async def plan(self, evidence, graph, policy, registry, snapshot, context, repair=None):
            batch = await super().plan(evidence, graph, policy, registry, snapshot, context, repair)
            first = batch.candidates[0]
            second = first.model_copy(update={"candidate_id": "second", "rank": 2})
            return BundleCandidateBatch(candidates=(first, second))

        def validate(self, batch, evidence, graph, policy):
            valid = tuple(
                super(TwoCandidates, self)
                .validate(BundleCandidateBatch(candidates=(candidate,)), evidence, graph, policy)
                .valid[0]
                for candidate in batch.candidates
            )
            return BundleValidationBatch(valid=valid)

        def render(
            self, media_by_episode, plan, policy, output_dir, deadline_at, evidence, attempt
        ):
            clip = super().render(
                media_by_episode, plan, policy, output_dir, deadline_at, evidence, attempt
            )
            clip.media.path.write_bytes(clip.media.path.read_bytes() + plan.candidate_id.encode())
            return clip.model_copy(
                update={
                    "media": clip.media.model_copy(
                        update={"sha256": hashlib.sha256(clip.media.path.read_bytes()).hexdigest()}
                    )
                }
            )

        async def review(self, clip, technical, policy, registry, snapshot, context):
            self.review_verdict = "fail" if clip.candidate_id == "first" else "pass"
            return await super().review(clip, technical, policy, registry, snapshot, context)

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials), pipeline="legacy")
    ops = TwoCandidates()
    if crash_before_publish:
        publish = store.publish_success
        crashed = False

        def crash_once(*args, **kwargs):
            nonlocal crashed
            if not crashed:
                crashed = True
                raise KeyboardInterrupt("crash before publication")
            return publish(*args, **kwargs)

        monkeypatch.setattr(store, "publish_success", crash_once)
        with pytest.raises(KeyboardInterrupt, match="crash before publication"):
            asyncio.run(run_job(job_id, store, ops=ops))
        assert store.get(job_id).status == "running"
        with store._db() as db:
            db.execute(
                "UPDATE jobs SET lease_until=? WHERE job_id=?",
                ((datetime.now(UTC) - timedelta(seconds=1)).isoformat(), job_id),
            )
    result = asyncio.run(run_job(job_id, store, ops=ops))
    assert result.status == "succeeded"
    assert [value for name, value in ops.calls if name == "review"] == [1, 2]
    assert store.budget_used(job_id, "recovery") == 1
    assert store.budget_used(job_id, "render") == 2
    assert store.budget_used(job_id, "review") == 2
    assert result.manifest["statistics"]["recovery_rounds"] == 1
    assert not list((tmp_path / "work" / job_id / "renders").rglob("*.mp4"))
    assert [value for name, value in ops.calls if name == "review"] == [1, 2]


def test_provider_failure_is_processing_failed_without_delivery(
    tmp_path, config_data, write_config, credentials
):
    import asyncio

    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore
    from auto_clip.providers.base import ProviderError

    class LinkFailure(FakeOps):
        async def link(self, evidence, registry, snapshot, context):
            raise ProviderError("provider unavailable", stage="arc_linking")

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials), pipeline="legacy")
    result = asyncio.run(run_job(job_id, store, ops=LinkFailure()))
    assert result.status == "processing_failed"
    assert result.manifest is None
    with pytest.raises(FileNotFoundError):
        store.artifact_path(job_id, "clip.mp4")


def test_crash_resume_reuses_complete_stages_and_old_worker_cannot_publish(
    tmp_path, config_data, write_config, credentials
):
    import asyncio

    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials), pipeline="legacy")
    ops = FakeOps(crash_once=True)
    with pytest.raises(KeyboardInterrupt, match="injected crash"):
        asyncio.run(run_job(job_id, store, ops=ops, worker_id="first"))
    assert store.get(job_id).status == "running"
    with store._db() as db:
        db.execute(
            "UPDATE jobs SET lease_until=? WHERE job_id=?",
            ((datetime.now(UTC) - timedelta(seconds=1)).isoformat(), job_id),
        )
    result = asyncio.run(run_job(job_id, JobStore(tmp_path), ops=ops, worker_id="second"))
    assert result.status == "succeeded"
    assert sum(name == "render" for name, _ in ops.calls) == 1
    assert sum(name == "perceive" for name, _ in ops.calls) == 2
    assert sum(name == "review" for name, _ in ops.calls) == 2
    stats = result.manifest["statistics"]
    assert stats["render_attempts"] == 1
    assert any(entry["stage"] == "render:1" and entry["cache_hit"] for entry in stats["stages"])
    subsequent = store.submit_uploads(uploads(), store.get(job_id).snapshot, pipeline="legacy", force=True)
    assert asyncio.run(run_job(subsequent, store, ops=ops)).status == "succeeded"
    assert sum(name == "render" for name, _ in ops.calls) == 1


def test_retry_after_consumes_one_persisted_transport_attempt_per_try(
    tmp_path, config_data, write_config, credentials
):
    import asyncio
    import time

    from auto_clip.jobs.budgets import BudgetExhausted, BudgetLedger
    from auto_clip.jobs.runner import _MeteredBackend
    from auto_clip.jobs.store import JobStore
    from auto_clip.providers.base import CallContext, CallResult, ProviderError

    class RetryBackend:
        def __init__(self):
            self.attempts = []

        async def generate(self, request, profile, context):
            self.attempts.append(context.attempt_no)
            if context.attempt_no == 1:
                raise ProviderError(
                    "limited",
                    stage="edit_planning",
                    code="provider_unavailable",
                    status_code=429,
                    retryable=True,
                    retry_after_s=0.05,
                )
            return CallResult(data={"ok": True}, configured_model=profile.model)

    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    store.submit_uploads(uploads(), snap)
    lease = store.claim("worker")
    backend = RetryBackend()
    metered = _MeteredBackend(backend, "edit_planning", BudgetLedger(store, lease), 2)
    from auto_clip.config import resolve_profile
    from auto_clip.jobs.runner import StoreRecorder

    context = CallContext(
        lease.job_id, "plan:1", lease.deadline_at, "edit_planning", StoreRecorder(store, lease)
    )
    started = time.perf_counter()
    result = asyncio.run(metered.generate(None, resolve_profile(snap, "edit_planning"), context))
    assert result.data == {"ok": True}
    assert time.perf_counter() - started >= 0.045
    assert backend.attempts == [1, 2]
    assert store.budget_used(lease.job_id, "planning") == 1
    with pytest.raises(BudgetExhausted):
        BudgetLedger(store, lease).next_transport_attempt("plan:1")


def test_retry_after_beyond_fixed_deadline_fails_without_second_call(
    tmp_path, config_data, write_config, credentials
):
    import asyncio

    from auto_clip.config import resolve_profile
    from auto_clip.jobs.budgets import BudgetLedger
    from auto_clip.jobs.runner import StoreRecorder, _MeteredBackend
    from auto_clip.jobs.store import JobStore
    from auto_clip.providers.base import CallContext, ProviderError

    class Limited:
        calls = 0

        async def generate(self, request, profile, context):
            self.calls += 1
            raise ProviderError(
                "limited",
                stage="edit_planning",
                status_code=429,
                retryable=True,
                retry_after_s=3600,
            )

    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    store.submit_uploads(uploads(), snap)
    lease = store.claim("worker")
    backend = Limited()
    metered = _MeteredBackend(backend, "edit_planning", BudgetLedger(store, lease), 2)
    context = CallContext(
        lease.job_id, "plan:1", lease.deadline_at, "edit_planning", StoreRecorder(store, lease)
    )
    with pytest.raises(ProviderError) as error:
        asyncio.run(metered.generate(None, resolve_profile(snap, "edit_planning"), context))
    assert error.value.code == "job_deadline_exceeded"
    assert backend.calls == 1
