"""Historical strategy labels come from the saved submission, including pre-selector jobs."""

import json

import pytest
from fastapi.testclient import TestClient

from auto_clip.api import create_app
from auto_clip.config import freeze_config, load_config
from auto_clip.jobs.store import JobStore
from tests.integration.test_bundle_job import snapshot, uploads


def test_series_and_job_history_keep_each_submitted_strategy(
    tmp_path, config_data, write_config, credentials,
):
    store = JobStore(tmp_path)
    original = snapshot(config_data, write_config, credentials)
    assert "editing_strategy" not in original.model_dump_json()
    first = store.submit_series(uploads(), original)
    config_data["output"] = {"editing_strategy": "enhanced"}
    enhanced = snapshot(config_data, write_config, credentials)
    second = store.submit_series(uploads(), enhanced)
    assert first != second

    # A restart with the default configuration must not relabel the second batch.
    client = TestClient(create_app(JobStore(tmp_path), snapshot_loader=lambda: original))
    batches = client.get("/api/batches").json()["batches"]
    expected = {first: "original", second: "enhanced"}
    assert {batch["batch_id"]: batch["editing_strategy"] for batch in batches} == expected
    expected_jobs = {}
    for batch_id, strategy in expected.items():
        batch = client.get(f"/batches/{batch_id}").json()
        assert batch["editing_strategy"] == strategy
        job, = batch["jobs"]
        assert job["editing_strategy"] == strategy
        expected_jobs[job["job_id"]] = strategy
        assert store.get(job["job_id"]).editing_strategy == strategy
    history = client.get("/api/history").json()["jobs"]
    assert {job["job_id"]: job["editing_strategy"] for job in history} == expected_jobs
    assert all("snapshot" not in item and "config" not in item for item in batches + history)


def test_v1_snapshot_history_uses_original(tmp_path, config_data, write_config, credentials):
    legacy = freeze_config(load_config(write_config(config_data), credentials))
    store = JobStore(tmp_path)
    job_id = store.submit_uploads(
        uploads(), snapshot(config_data, write_config, credentials), pipeline="legacy",
    )
    with store._db() as db:
        db.execute(
            "UPDATE jobs SET snapshot_json=?, config_hash=? WHERE job_id=?",
            (legacy.model_dump_json(), legacy.sha256, job_id),
        )
    item, = store.history(limit=1, offset=0)["jobs"]
    assert item["editing_strategy"] == "original"


@pytest.mark.parametrize("public", [
    {"outcome": "fallback", "fallback_reason": "technical_failed", "changed_segments": []},
    {"outcome": "base", "changed_segments": []},
    {"outcome": "enhanced", "story": {"motion_windows": 2, "motion_releases": 1}},
    {"outcome": "enhanced", "delivered_segment_count": 12,
     "story": {"multimodal_peaks": 1, "explained_reactions": 3}},
    {"outcome": "enhanced", "story": {"adjusted_joins": 2, "restored_lines": 1}},
    {"outcome": "enhanced", "story": {
        "semantic_bridges": 2, "state_bridges": 0, "climax_joins": 3,
    }},
    {"outcome": "enhanced", "story": {
        "completed_scenes": 1, "identity_tracks": 2, "peak_groups": 3,
    }},
])
def test_enhancement_summary_follows_verified_delivery_only(
    tmp_path, config_data, write_config, credentials, public,
):
    original = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    batch = store.submit_series(
        uploads(), original.with_editing_strategy("enhanced"), pipeline="enhanced-1",
    )
    job, = store.list_jobs()
    lease = store.claim("test", job_id=job.job_id)
    counts = {"semantic_bridges": 1, "completed_scenes": 1, "identity_tracks": 2, "peak_groups": 3}
    story = {**public.get("story", counts), "private_evidence": "hidden"}
    store.checkpoint(lease, "enhanced", "delivery", {"value": {
        "sha256": "c" * 64, "summary": {**public, "internal": "hidden", "story": story},
        "raw": "hidden",
    }})
    client = TestClient(create_app(store, snapshot_loader=lambda: original))

    def results():
        return [
            client.get(f"/jobs/{job.job_id}").json(),
            client.get(f"/batches/{batch}").json()["jobs"][0],
            client.get("/api/history").json()["jobs"][0],
        ]

    assert all("enhancement" not in item for item in results())
    for digit in ("a", "c"):
        with store._db() as db:
            db.execute("UPDATE jobs SET status='succeeded',manifest_json=? WHERE job_id=?",
                       (json.dumps({"clip_hash": digit * 64, "files": []}), job.job_id))
        assert all(item.get("enhancement") == (public if digit == "c" else None) for item in results())
