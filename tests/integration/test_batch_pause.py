"""A persisted batch pause fences worker leases and suspends the processing clock."""

import asyncio
import threading
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from auto_clip.api import create_app
from auto_clip.cli import main
from auto_clip.jobs.runner import run_job
from auto_clip.jobs.store import JobStore, StaleLeaseError
from auto_clip.media.timeline import MediaError
from tests.integration.test_bundle_job import snapshot
from tests.integration.test_series_batch import _submit


def test_resume_waits_for_previous_epoch_encoder(tmp_path, config_data, write_config, credentials):
    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    batch_id = _submit(client, 2).json()["batch_id"]
    old = store.claim("old")
    assert store.acquire_encode_slot(old, 1)
    store.pause_batch(batch_id)
    store.resume_batch(batch_id)
    new = store.claim("new", job_id=old.job_id)
    assert new.epoch > old.epoch
    assert not store.acquire_encode_slot(new, 1)
    store.release_encode_slot(old)
    assert store.acquire_encode_slot(new, 1)


def test_cancelling_render_drains_native_worker_before_return():
    from auto_clip.media.timeline import _MEDIA_CANCEL, render_in_thread

    async def scenario():
        loop = asyncio.get_running_loop()
        started, stopping = asyncio.Event(), asyncio.Event()
        finish = threading.Event()

        def native_render():
            loop.call_soon_threadsafe(started.set)
            assert _MEDIA_CANCEL.get().wait(5)
            loop.call_soon_threadsafe(stopping.set)
            assert finish.wait(5)
            raise MediaError("media_failed", "Media processing cancelled")

        render = asyncio.create_task(render_in_thread(native_render))
        try:
            await asyncio.wait_for(started.wait(), 5)
            render.cancel()
            await asyncio.wait_for(stopping.wait(), 5)
            render.cancel()
            await asyncio.sleep(0)
            assert not render.done()
        finally:
            finish.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(render, 5)

    asyncio.run(scenario())


@pytest.mark.parametrize("pause_at", ["last_episode", "render"])
def test_pause_reclaims_shared_perception_and_resumes_without_rebilling_models(
    tmp_path, config_data, write_config, credentials, monkeypatch, pause_at,
):
    from auto_clip.jobs import output_first
    from auto_clip.providers.base import CallResult
    from auto_clip.providers.registry import ProviderRegistry
    from tests.fixtures.build_media import build_media
    from tests.integration.test_output_first_job import _visual_plan

    config_data["providers"]["vision"]["max_retries"] = 0
    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path / "store")
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    contents = [
        build_media(tmp_path / f"{i}.mov", duration=4+i, audio=False).read_bytes()
        for i in (1, 2)
    ]
    batch_id = _submit(client, 2, contents=contents).json()["batch_id"]
    job_id, = store.pending_job_ids()
    calls = []

    class Backend:
        async def generate(self, request, profile, context):
            calls.append(context.logical_call_id)
            if request.role == "episode_understanding":
                data = {"observations": [
                    {"start_ms": 0, "end_ms": 4000, "description": "A person makes a choice."},
                ]}
            else:
                data = {"candidates": [_visual_plan(request.payload["episodes"], [4000, 4000])]}
            return CallResult(data=data, configured_model=profile.model)

    def registry(snap):
        return ProviderRegistry(snap, factories={"gemini": lambda *_: Backend()})

    async def pause_before_render(*args, **kwargs):
        store.pause_batch(batch_id)
        raise MediaError("media_failed", "worker fenced")

    saved = 0
    persist = store.cache_put

    def pause_after_last_episode(lease, stage, *args, **kwargs):
        nonlocal saved
        persist(lease, stage, *args, **kwargs)
        if stage == "output-perception":
            saved += 1
            if saved == 2:
                store.pause_batch(batch_id)

    with monkeypatch.context() as patch:
        if pause_at == "render":
            patch.setattr(output_first, "_render", pause_before_render)
        else:
            patch.setattr(store, "cache_put", pause_after_last_episode)
        paused = asyncio.run(run_job(job_id, store, registry_factory=registry))
    assert paused.status == "paused", paused.reason
    assert not (store.root / "work" / job_id / "perception").exists()
    with store._db() as db:
        assert db.execute("SELECT count(*) FROM perception_cache").fetchone()[0] == 0
    before = calls.copy()
    store.resume_batch(batch_id)
    completed = asyncio.run(run_job(job_id, store, registry_factory=registry))
    assert completed.status == "succeeded", completed.reason
    if pause_at == "render":
        assert calls == before
    else:
        assert [call for call in calls if call.endswith(":understand")] == before


def test_paused_windows_survive_restart_and_resume_with_remaining_time(
    tmp_path, config_data, write_config, credentials,
):
    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    batch_id = _submit(client, 3).json()["batch_id"]
    done, active, waiting = store.pending_job_ids()
    other_id = _submit(client, 2, start=10).json()["batch_id"]
    now = datetime.now(UTC)
    completed = store.claim("worker", job_id=done, now=now)
    store.finish_failure(completed, "no_suitable_clip", "no footage", now=now)
    lease = store.claim("worker", job_id=active, now=now)
    store.checkpoint(lease, "perception", "ep-2", {"saved": True}, now=now)
    store.reserve_budget(lease, "planning", "plan:1", 2, now=now)
    assert store.acquire_encode_slot(lease, 1, now=now)

    pause = now + timedelta(seconds=10)
    assert store.pause_batch(batch_id, now=pause) == 2
    assert store.pause_batch(batch_id, now=pause + timedelta(seconds=5)) == 0
    with pytest.raises(StaleLeaseError):
        store.checkpoint(lease, "perception", "ep-2", {}, now=pause)
    other = store.claim("other-worker", now=pause)
    assert store.get(other.job_id).batch_id == other_id
    assert not store.acquire_encode_slot(other, 1, now=pause)
    store.release_encode_slot(lease)
    assert store.acquire_encode_slot(other, 1, now=pause)
    store.finish_failure(other, "rejected_input", "test", now=pause)
    assert client.get(f"/jobs/{active}").json()["status"] == "paused"

    restarted = JobStore(tmp_path)
    resume = pause + timedelta(days=3)
    assert restarted.pending_job_ids() == ()
    assert restarted.claim("new-worker", now=resume, job_id=active) is None
    state = restarted.batch_details(batch_id)
    assert state["status"] == "paused" and state["total"] == 3
    assert state["counts"]["paused"] == 2 and state["counts"]["failed"] == 1
    assert restarted.get(done).reason == "no footage"
    entries = {j["job_id"]: j for j in restarted.history(limit=10, offset=0, now=resume)["jobs"]}
    assert entries[active]["status"] == "paused" and entries[active]["finished_at"] is None
    assert entries[active]["processing_ms"] == 10_000
    assert entries[waiting]["processing_ms"] is None

    assert restarted.resume_batch(batch_id, now=resume) == 2
    assert restarted.resume_batch(batch_id, now=resume + timedelta(days=1)) == 0
    assert restarted.pending_job_ids() == (active, waiting)
    resumed = restarted.claim("new-worker", now=resume)
    assert resumed.job_id == active and resumed.epoch > lease.epoch
    assert resumed.deadline_at - resume == lease.deadline_at - pause
    assert restarted.get_checkpoint(active, "perception", "ep-2") == {"saved": True}
    assert restarted.budget_used(active, "planning") == 1
    finish = resume + timedelta(seconds=5)
    restarted.finish_failure(resumed, "no_suitable_clip", "checked", now=finish)
    record = next(j for j in restarted.history(limit=10, offset=0, now=finish)["jobs"]
                  if j["job_id"] == active)
    assert record["processing_ms"] == 15_000
    next_lease = restarted.claim("new-worker", now=finish)
    assert next_lease.job_id == waiting
    assert next_lease.deadline_at - finish == timedelta(seconds=snap.config.execution.job_timeout_s)


def test_pause_and_resume_cli_target_one_existing_batch(
    tmp_path, config_data, write_config, credentials,
):
    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    batch_id = _submit(client, 2).json()["batch_id"]
    options = ["--data-dir", str(tmp_path), "--batch-id", batch_id]
    assert main(["pause-batch", *options]) == 0
    assert client.get("/api/batches").json()["batches"][0]["status"] == "paused"
    assert main(["resume-batch", *options]) == 0
    assert client.get("/api/batches").json()["batches"][0]["status"] == "queued"
    assert main(["pause-batch", "--data-dir", str(tmp_path), "--batch-id", "missing"]) == 2


def test_pause_migrates_existing_batch_without_losing_queued_jobs(
    tmp_path, config_data, write_config, credentials,
):
    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    batch_id = _submit(client, 2).json()["batch_id"]
    job_id, = store.pending_job_ids()
    with store._db() as db:
        db.execute("ALTER TABLE jobs DROP COLUMN paused_at")
        db.execute("ALTER TABLE jobs DROP COLUMN paused_processing_ms")
    migrated = JobStore(tmp_path)
    assert migrated.pause_batch(batch_id) == 1
    assert migrated.resume_batch(batch_id) == 1
    assert migrated.pending_job_ids() == (job_id,)


def test_worker_handles_failure_arriving_after_batch_is_paused(
    tmp_path, config_data, write_config, credentials, monkeypatch,
):
    from auto_clip.jobs import output_first

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    batch_id = _submit(client, 2).json()["batch_id"]
    job_id, = store.pending_job_ids()

    async def interrupted_operation(*_):
        store.pause_batch(batch_id)
        stale = store.root / "work" / job_id / "perception" / "epoch-1" / "late.wav"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_bytes(b"stale worker output")
        raise MediaError("input_invalid", "decoder returned an error after pause")

    monkeypatch.setattr(output_first, "execute_output_first", interrupted_operation)
    result = asyncio.run(run_job(job_id, store))
    assert result.status == "paused" and result.reason is None
    assert not (store.root / "work" / job_id / "perception").exists()


def test_resume_and_new_worker_can_write_while_pause_removes_detached_files(
    tmp_path, config_data, write_config, credentials, monkeypatch,
):
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    batch_id = _submit(client, 2).json()["batch_id"]
    job_id, = store.pending_job_ids()
    store.claim("first", job_id=job_id)
    path = store.root / "work" / job_id / "perception" / "proxy.mp4"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"from the fenced worker")
    entered, resume = Event(), Event()
    delete = shutil.rmtree

    def blocked(target):
        entered.set()
        assert resume.wait(10)
        return delete(target)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(shutil, "rmtree", blocked)
        pause = pool.submit(store.pause_batch, batch_id)
        try:
            assert entered.wait(5)
            assert store.resume_batch(batch_id) == 1
            lease = store.claim("second", job_id=job_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"from the resumed worker")
            store.cache_put(lease, "output-perception", "new", {"result": 2})
        finally:
            resume.set()
        assert pause.result() == 1
    assert path.read_bytes() == b"from the resumed worker"
    assert store.cache_get("output-perception", "new", scope=batch_id) == {"result": 2}
