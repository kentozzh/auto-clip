"""Whole-series uploads use the regular worker and publish each window independently."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

from auto_clip.api import create_app
from auto_clip.jobs.exports import drama_title
from auto_clip.jobs.runner import run_job
from auto_clip.jobs.store import JobStore, UploadLimits
from auto_clip.media.timeline import MediaError
from auto_clip.providers.base import CallResult, ProviderError
from auto_clip.providers.registry import ProviderRegistry
from tests.fixtures.build_media import build_media
from tests.integration.test_bundle_job import snapshot
from tests.integration.test_output_first_job import _visual_plan


@pytest.mark.parametrize(("source", "title"), [
    ("Demo Series - E01.mp4", "Demo Series"),
    ("示例剧2024【第十二集】.mp4", "示例剧2024"),
    ("EP02 - My Drama.mov", "My Drama"),
])
def test_drama_title_keeps_title_and_removes_episode_marker(source, title):
    assert drama_title(source) == title


def _submit(client, count, *, force=False, start=1, bad_order=False, contents=None):
    if contents is None:
        contents = [bytes([index]) for index in range(count)]
    indices = list(range(start, start + count))
    if bad_order:
        indices[1] += 1
    episodes = [
        {"episode_id": f"ep-{index}", "episode_index": index, "file_index": offset}
        for offset, index in enumerate(indices)
    ]
    return client.post(
        "/batches",
        data={"metadata": json.dumps({"episodes": episodes}), "force": str(force)},
        files=[
            ("files", (f"Sample Show - EP{start + index:02}.mp4", content, "video/mp4"))
            for index, content in enumerate(contents)
        ],
    )


def test_batch_creates_every_contiguous_window_and_shares_uploads(
    tmp_path, config_data, write_config, credentials,
):
    store = JobStore(tmp_path, upload_limits=UploadLimits(total_bytes=8, series_total_bytes=50))
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))

    response = _submit(client, 10, start=5)
    assert response.status_code == 202
    batch_id = response.json()["batch_id"]
    batch = client.get(f"/batches/{batch_id}").json()
    assert batch["status"] == "queued"
    assert batch["total"] == 24
    assert [(item["first_episode"], item["last_episode"]) for item in batch["jobs"]] == [
        (start, start + width - 1) for width in (2, 3, 4) for start in range(5, 16 - width)
    ]
    assert all(item["download_url"] is None for item in batch["jobs"])
    jobs = store.list_jobs()
    assert all(job.pipeline == "output-first-1" and job.snapshot.sha256 == snap.sha256 for job in jobs)
    paths = {item.asset.path for job in jobs for item in job.bundle.episodes}
    assert len(paths) == 10 and len({path.parent for path in paths}) == 1
    assert len(list((tmp_path / "inputs").glob("*/*"))) == 10
    assert _submit(client, 10, start=5).json()["batch_id"] == batch_id
    assert _submit(client, 10, start=5, force=True).json()["batch_id"] != batch_id
    assert len(list((tmp_path / "inputs").glob("*/*"))) == 10
    assert client.get(f"/batches/{batch_id}/view").status_code == 200
    assert client.get("/api/batches").json()["total"] == 2
    assert client.get("/batches/missing").status_code == 404


def test_content_identical_episode_keeps_both_batch_paths_after_upgrade(
    tmp_path, config_data, write_config, credentials,
):
    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    old_batch = _submit(client, 2, contents=[b"same episode", b"old episode!"]).json()["batch_id"]
    store.pause_batch(old_batch)
    old_job, = store.list_jobs()
    old_path = old_job.bundle.episodes[0].asset.path
    with store._db() as db:
        db.execute("DROP TABLE IF EXISTS input_content")

    store = JobStore(tmp_path)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    new_batch = _submit(client, 2, start=3, contents=[b"new episode!", b"same episode"]).json()["batch_id"]
    new_job, = [job for job in store.list_jobs() if job.batch_id == new_batch]
    changed_path, repeated_path = (episode.asset.path for episode in new_job.bundle.episodes)
    assert old_path != repeated_path
    assert old_path.name == "0001.mp4" and repeated_path.name == "0004.mp4"
    assert old_path.read_bytes() == repeated_path.read_bytes() == b"same episode"
    assert old_path.samefile(repeated_path)
    assert not old_path.samefile(changed_path)
    assert store.get(old_job.job_id).status == "paused"


def test_queued_batch_windows_get_full_processing_time_on_claim(
    tmp_path, config_data, write_config, credentials,
):
    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    batch_id = _submit(client, 3).json()["batch_id"]
    first, second, third = store.list_jobs()
    late = first.deadline_at + timedelta(seconds=1)
    store = JobStore(tmp_path)
    lease = store.claim("worker", now=late)
    assert lease.job_id == first.job_id
    assert lease.deadline_at == late + timedelta(seconds=snap.config.execution.job_timeout_s)
    other = store.claim("second-worker", now=late)
    assert other.job_id == second.job_id
    assert store.claim("third-worker", now=late) is None
    store.finish_failure(lease, "no_suitable_clip", "story rejected", now=late)
    assert store.claim("worker", now=late, job_id=third.job_id).job_id == third.job_id
    state = client.get(f"/batches/{batch_id}").json()
    assert state["status"] == "running"
    assert state["counts"] == {"queued": 0, "running": 2, "succeeded": 0, "failed": 1}
    assert state["jobs"][0]["reason"] == "story rejected"


def test_batch_validation_leaves_no_jobs(tmp_path, config_data, write_config, credentials):
    store = JobStore(tmp_path, upload_limits=UploadLimits(per_file_bytes=5, series_total_bytes=8))
    client = TestClient(
        create_app(store, snapshot_loader=lambda: snapshot(config_data, write_config, credentials))
    )
    assert _submit(client, 1).status_code == 422
    assert _submit(client, 3, bad_order=True).status_code == 422
    assert _submit(client, 3, contents=[b"1", b"123456", b"3"]).status_code == 413
    assert _submit(client, 9).status_code == 413
    assert store.list_jobs() == ()
    assert not list((tmp_path / "inputs").iterdir())
    assert client.get("/api/batches").json()["total"] == 0


def test_failed_window_does_not_stop_the_batch(tmp_path, config_data, write_config, credentials):
    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    batch_id = _submit(client, 3).json()["batch_id"]
    for job in store.list_jobs():
        assert asyncio.run(run_job(job.job_id, store)).status == "rejected_input"
    result = client.get(f"/batches/{batch_id}").json()
    assert result["status"] == "failed"
    assert result["counts"]["failed"] == 3
    assert all(item["reason"] and item["download_url"] is None for item in result["jobs"])


def test_batch_reuses_perception_and_delivers_verified_clips(
    tmp_path, config_data, write_config, credentials, monkeypatch,
):
    from auto_clip.jobs import output_first as pipeline

    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path / "store")
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    contents = [
        build_media(tmp_path / f"ep-{i}.mov", duration=5 + i, audio=False, fps=5).read_bytes()
        for i in range(4)
    ]
    batch_id = _submit(client, 4, contents=contents).json()["batch_id"]
    vision_calls = []

    class Backend:
        async def generate(self, request, profile, context):
            if request.role == "episode_understanding":
                vision_calls.append(context.logical_call_id)
                result = {"observations": [
                    {"start_ms": 0, "end_ms": 3000, "description": "A character opens a door."},
                ]}
            else:
                episodes = request.payload["episodes"]
                plan = _visual_plan(episodes, [3000] * len(episodes))
                ids = [item["episode_id"] for item in episodes]
                if ids == ["ep-2", "ep-3"]:
                    plan["segments"][0]["last"] = "ep-3:v1"
                result = {"candidates": [plan, plan] if ids == ["ep-1", "ep-2"] else [plan]}
            return CallResult(data=result, configured_model=profile.model)

    render = pipeline.render_bundle_clip

    def render_candidate(media, plan, *args, **kwargs):
        if set(media) == {"ep-1", "ep-2"} and plan.candidate_id == "candidate-1":
            raise MediaError("media_failed", "First candidate failed to encode")
        return render(media, plan, *args, **kwargs)

    monkeypatch.setattr(pipeline, "render_bundle_clip", render_candidate)

    def process_window(job_id):
        return asyncio.run(run_job(
            job_id, store,
            registry_factory=lambda config: ProviderRegistry(
                config, factories={"gemini": lambda *_: Backend()}
            ),
        ))

    first, *remaining = store.pending_job_ids()
    assert process_window(first).status == "succeeded"
    assert len(vision_calls) == 2
    store.pause_batch(batch_id)
    forced_id = _submit(client, 4, contents=contents, force=True).json()["batch_id"]
    forced_first = store.batch_details(forced_id)["jobs"][0]["job_id"]
    assert process_window(forced_first).status == "succeeded"
    assert len(vision_calls) == 4
    assert not store.get_checkpoint(forced_first, "perception", "ep-1")["cache_hit"]
    assert not (store.root / "work" / first / "perception").exists()

    store.resume_batch(batch_id)
    for job_id in remaining:
        process_window(job_id)
    # Resume rebuilds the reclaimed media and reuses this batch's paid vision branches.
    assert sorted(vision_calls[4:]) == ["ep-3:understand", "ep-4:understand"]
    key = store.get_checkpoint(first, "perception", "ep-1")["cache_key"]
    assert store.cache_get("output-perception", key, scope=batch_id) is None
    assert store.cache_get("output-perception", key, scope=forced_id) is not None
    assert not (store.root / "work" / first / "perception").exists()
    assert (store.root / "work" / forced_first / "perception").is_dir()
    result = client.get(f"/batches/{batch_id}").json()
    assert result["status"] == "partial"
    assert result["counts"] == {"queued": 0, "running": 0, "succeeded": 5, "failed": 1}
    for item in result["jobs"]:
        if (item["first_episode"], item["last_episode"]) == (2, 3):
            assert item["status"] == "no_suitable_clip"
            assert item["download_url"] is None
            continue
        assert item["actual_duration_ms"] == 3000 * (
            item["last_episode"] - item["first_episode"] + 1
        )
        if (item["first_episode"], item["last_episode"]) == (1, 2):
            retry = store.get_checkpoint(item["job_id"], "recovery", "round:1")
            assert retry["action"]["plan"]["candidate_id"] == "candidate-2"
        download = client.get(item["download_url"])
        assert download.status_code == 200 and download.content[4:8] == b"ftyp"
        name = f"Sample Show第{item['first_episode']}-{item['last_episode']}集.mp4"
        assert name in unquote(download.headers["content-disposition"])
        exported = store.root / "成片" / "Sample Show" / name
        assert exported.read_bytes() == download.content
    assert set(store.export_finished()) == set((store.root / "成片").glob("*/*.mp4"))


def test_same_cut_from_different_submissions_has_distinct_names_and_batch_folders(
    tmp_path, config_data, write_config, credentials,
):
    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    used = ("ep-1", "ep-2")
    for batch_number in (1, 2):
        batch_id = _submit(client, 4, force=True).json()["batch_id"]
        jobs = store.batch_details(batch_id)["jobs"]
        for item in jobs:
            if item["first_episode"] != 1:
                continue
            job = store.get(item["job_id"])
            with store._db() as db:
                db.execute("BEGIN IMMEDIATE")
                path = store._export_path(db, job, used)
            folder = "Sample Show" if batch_number == 1 else "Sample Show（第2批）"
            last = item["last_episode"]
            suffix = "" if last == 2 else f"（提交第1-{last}集）"
            assert path == tmp_path / "成片" / folder / f"Sample Show第1-2集{suffix}.mp4"


@pytest.mark.parametrize(("failure", "status", "reason"), [
    ("vision", "no_suitable_clip", "evidence"),
    ("planning", "processing_failed", "provider_unavailable"),
    ("empty_candidates", "no_suitable_clip", "returned no candidates"),
    ("analysis_deadline", "processing_failed", "deadline"),
    ("render", "processing_failed", "render"),
    ("render_deadline", "processing_failed", "deadline"),
    ("technical", "processing_failed", "technical"),
])
def test_model_and_render_faults_finish_without_delivery(
    tmp_path, config_data, write_config, credentials, monkeypatch, failure, status, reason,
):
    from auto_clip.jobs import output_first as pipeline

    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path / "store")
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    contents = [
        build_media(tmp_path / f"ep-{i}.mov", duration=5 + i, audio=failure == "vision").read_bytes()
        for i in range(2)
    ]
    batch_id = _submit(client, 2, contents=contents).json()["batch_id"]
    job_id, = store.pending_job_ids()
    cloud_roles = []

    class Backend:
        async def transcribe(self, audio, profile, context):
            cloud_roles.append("asr")
            raise ProviderError("ASR unavailable", stage="asr")

        async def generate(self, request, profile, context):
            cloud_roles.append(request.role)
            if request.role == "episode_understanding":
                if failure == "vision":
                    raise ProviderError("Vision unavailable", stage=request.role)
                result = {"observations": [
                    {"start_ms": 0, "end_ms": 3000, "description": "A character opens a door."},
                ]}
            else:
                if failure == "planning":
                    raise ProviderError("private-provider-message", stage=request.role)
                candidates = [] if failure == "empty_candidates" else [
                    _visual_plan(request.payload["episodes"], [3000, 3000])
                ]
                result = {"candidates": candidates}
            return CallResult(data=result, configured_model=profile.model)

    if failure == "analysis_deadline":
        monkeypatch.setattr(pipeline, "_analysis_deadline", lambda *_: datetime.now(UTC))
    if failure in {"render", "render_deadline"}:
        def fail_primary(media, plan, *args, **kwargs):
            code = "job_deadline_exceeded" if failure == "render_deadline" else "media_failed"
            raise MediaError(code, "private-encoder-command")

        monkeypatch.setattr(pipeline, "render_bundle_clip", fail_primary)
    if failure == "technical":
        def fail_decode(*args, **kwargs):
            raise MediaError("media_failed", "private-media-path")

        monkeypatch.setattr(pipeline, "check_bundle_technical", fail_decode)

    job = asyncio.run(run_job(
        job_id, store,
        registry_factory=lambda config: ProviderRegistry(
            config, factories={"gemini": lambda *_: Backend(), "deepgram": lambda *_: Backend()}
        ),
    ))
    result, = client.get(f"/batches/{batch_id}").json()["jobs"]
    assert job.status == status, job.reason
    assert reason in result["reason"].lower()
    assert "private-" not in result["reason"]
    assert result["download_url"] is None
    assert job.manifest is None
    assert store.get_checkpoint(job_id, "fallback", "local") is None
    assert store.budget_used(job_id, "fallback_render") == 0
    if failure == "planning":
        assert cloud_roles.count("edit_planning") == 2
        for attempt in ("direct:1", "direct:2"):
            rejection = store.get_checkpoint(job_id, "planning", attempt)["rejected"]
            assert "private-" not in str(rejection)
    if failure == "analysis_deadline":
        assert cloud_roles == []
    if failure == "vision":
        assert cloud_roles.count("asr") == 2
        assert "edit_planning" not in cloud_roles
