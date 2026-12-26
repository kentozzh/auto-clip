"""The local operator pages expose the existing multi-episode job contract."""

import asyncio
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from auto_clip.api import create_app
from auto_clip.jobs.runner import run_job
from auto_clip.jobs.store import JobStore
from auto_clip.providers.base import CallEvent, Usage
from tests.integration.test_bundle_api import _upload
from tests.integration.test_bundle_job import FakeOps, snapshot, uploads


def test_upload_page_shows_current_source_duration_limit(
    tmp_path, config_data, write_config, credentials, monkeypatch,
):
    for name, value in credentials.items():
        monkeypatch.setenv(name, value)
    config_path = write_config(config_data)
    client = TestClient(create_app(JobStore(tmp_path), config_path=config_path))
    assert "每集最长 5 分钟" in client.get("/").text

    for seconds, label in [(600, "10 分钟"), (75, "75 秒")]:
        config_data["execution"] = {"max_source_duration_s": seconds}
        write_config(config_data)
        page = client.get("/")
        assert page.status_code == 200
        assert f"每集最长 {label}" in page.text
        assert not any(secret in page.text for secret in credentials.values())


def test_upload_page_keeps_history_accessible_without_valid_config(tmp_path):
    client = TestClient(create_app(JobStore(tmp_path), config_path=tmp_path / "missing.yaml"))
    page = client.get("/")
    assert page.status_code == 200 and 'href="/history"' in page.text
    assert "每集最长" not in page.text


def test_upload_page_accepts_ordered_bundle_and_links_to_job(
    tmp_path, config_data, write_config, credentials
):
    store = JobStore(tmp_path)
    client = TestClient(
        create_app(store, snapshot_loader=lambda: snapshot(config_data, write_config, credentials))
    )
    page = client.get("/")
    assert page.status_code == 200
    assert 'id="upload-form"' in page.text
    assert 'id="episode-files"' in page.text
    assert 'type="file"' in page.text and "multiple" in page.text
    assert 'id="submit-button"' in page.text
    assert 'id="upload-error"' in page.text
    assert 'id="upload-progress"' in page.text
    assert "episode_index" in page.text and "file_index" in page.text
    assert "moveEpisode" in page.text
    assert "selectedFiles.map" in page.text
    assert 'fetch("/batches"' in page.text
    assert "/view" in page.text
    assert "/jobs</code>" not in page.text

    job_id = _upload(client).json()["job_id"]
    view = client.get(f"/jobs/{job_id}/view")
    assert view.status_code == 200
    assert 'id="job-status"' in view.text
    assert 'id="job-stage"' in view.text
    assert 'id="job-reason"' in view.text
    assert 'id="artifacts"' in view.text
    assert 'id="refresh-error"' in view.text
    assert 'fetch(`/jobs/${encodeURIComponent(jobId)}`' in view.text
    assert 'status === "succeeded"' in view.text
    assert "textContent" in view.text
    assert client.get("/jobs/not-a-job/view").status_code == 404


def test_history_exposes_attempts_and_frozen_wall_time(tmp_path, config_data, write_config, credentials):
    config_data["providers"]["visual"] = {
        "type": "bailian", "api_key_env": "TEST_BAILIAN",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    }
    config_data["profiles"]["visual"] = {"provider": "visual", "model": "qwen3.8-omni-flash"}
    config_data["roles"]["episode_understanding"] = "visual"
    credentials["TEST_BAILIAN"] = "private-credential"
    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    now = datetime.now(UTC)
    old_id = store.submit_uploads(uploads(), snap, now=now - timedelta(seconds=30))
    lease = store.claim("old-worker", now=now - timedelta(seconds=29))
    store.finish_failure(lease, "rejected_input", "legacy", now=now - timedelta(seconds=28))
    with store._db() as db:
        db.execute("UPDATE jobs SET finished_at=NULL WHERE job_id=?", (old_id,))

    new_id = store.submit_uploads(uploads(), snap, now=now, force=True)
    lease = store.claim("worker", now=now + timedelta(seconds=2))
    for attempt in (1, 2, 3):
        for event_type in ("started", "succeeded"):
            if event_type == "succeeded" and attempt == 3:
                continue
            store.record_call_event(lease, CallEvent(
                logical_call_id="ep-1:understand", attempt_no=attempt, event_type=event_type,
                at=now, phase="generate", usage=(
                    Usage(input_tokens=100, output_tokens=20, cached_input_tokens=40)
                    if event_type == "succeeded" and attempt == 1 else Usage()
                ),
                elapsed_ms=attempt * 400 if event_type == "succeeded" else 0,
            ))
    store.record_call_event(lease, CallEvent(
        logical_call_id="ep-1:understand", attempt_no=1, event_type="failed",
        at=now, phase="generate", elapsed_ms=0, error_code="content_filtered",
    ))
    store.checkpoint(lease, "perception", "ep-1", {"elapsed_ms": 1200, "cache_hit": True})
    store.checkpoint(lease, "render", "1", {"warning": "no time recorded"})
    store.reserve_budget(lease, "understanding", "ep-1:understand", 2)
    store.finish_failure(lease, "processing_failed", "invalid model result",
                         now=now + timedelta(seconds=12))
    client = TestClient(create_app(store))
    assert 'href="/history"' in client.get("/").text
    assert 'href="/history"' in client.get(f"/jobs/{new_id}/view").text
    history_html = client.get("/history").text
    assert "提交记录" in history_html and "执行耗时" in history_html
    result = client.get("/api/history?limit=1")
    assert result.headers["cache-control"] == "no-store"
    page = result.json()
    assert page["total"] == 2
    item, = page["jobs"]
    assert item["job_id"] == new_id
    assert item["elapsed_ms"] == 12_000 and item["queue_wait_ms"] == 2_000
    assert item["status"] == "processing_failed" and item["reason"] == "invalid model result"
    assert item["usage"]["api_calls"] == 3
    assert item["usage"]["input_tokens"] == 100
    assert item["usage"]["estimated_cost_cny"] == "0.000106"
    assert item["usage"]["unpriced_calls"] == 2
    assert [call["attempt_no"] for call in item["calls"]] == [1, 2, 3]
    assert item["calls"][1]["input_tokens"] is None
    assert [call["elapsed_ms"] for call in item["calls"]] == [400, 800, None]
    assert item["calls"][0]["timing_status"] == "failed"
    assert item["calls"][2]["timing_status"] == "incomplete"
    assert item["calls"][0]["episode_index"] == 1
    assert [(step["stage"], step["episode_index"], step["elapsed_ms"], step["cache_hit"])
            for step in item["stages"]] == [("perception", 1, 1200, True)]
    assert "private-credential" not in result.text and str(tmp_path) not in result.text
    assert store.statistics(new_id, now=now + timedelta(hours=1)).elapsed_ms == 12_000
    legacy, = client.get("/api/history?limit=1&offset=1").json()["jobs"]
    assert legacy["job_id"] == old_id and legacy["elapsed_ms"] is None
    assert legacy["usage"]["input_tokens"] is None
    assert legacy["usage"]["estimated_cost_cny"] == "0"


def test_history_reads_legacy_success_time_and_links_download(
    tmp_path, config_data, write_config, credentials,
):
    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    job_id = store.submit_uploads(uploads(), snap, pipeline="legacy")
    assert asyncio.run(run_job(job_id, store, ops=FakeOps())).status == "succeeded"
    job = store.get(job_id)
    current, = store.history(limit=20, offset=0)["jobs"]
    assert current["finished_at"] is not None
    assert current["elapsed_ms"] >= job.manifest["statistics"]["elapsed_ms"]
    with store._db() as db:
        db.execute("UPDATE jobs SET finished_at=NULL WHERE job_id=?", (job_id,))
    item, = TestClient(create_app(store)).get("/api/history").json()["jobs"]
    assert item["elapsed_ms"] == job.manifest["statistics"]["elapsed_ms"]
    assert item["download_url"] == f"/jobs/{job_id}/artifacts/clip.mp4"


def test_history_freezes_expired_queued_job(tmp_path, config_data, write_config, credentials):
    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    now = datetime.now(UTC)
    job_id = store.submit_uploads(uploads(), snap, now=now)
    expiry = store.get(job_id).deadline_at
    assert store.claim("worker", now=expiry) is None
    entry, = store.history(limit=20, offset=0, now=expiry + timedelta(hours=1))["jobs"]
    assert entry["status"] == "processing_failed"
    assert entry["elapsed_ms"] == entry["queue_wait_ms"] == snap.config.execution.job_timeout_s * 1000
    assert entry["processing_ms"] is None
    assert entry["usage"]["api_calls"] == 0
