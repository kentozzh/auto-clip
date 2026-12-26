"""Internal ordered multi-file upload, status and gated artifact access."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from tests.integration.test_bundle_job import FakeOps, snapshot, uploads


def _upload(client, *, first=b"first", second=b"second", indices=(1, 2)):
    metadata = {
        "episodes": [
            {"episode_id": "ep-1", "episode_index": indices[0], "file_index": 0},
            {"episode_id": "ep-2", "episode_index": indices[1], "file_index": 1},
        ]
    }
    return client.post(
        "/jobs",
        data={"metadata": json.dumps(metadata)},
        files=[
            ("files", ("same.mp4", first, "video/mp4")),
            ("files", ("same.mp4", second, "video/mp4")),
        ],
    )


def test_upload_status_and_success_only_download(tmp_path, config_data, write_config, credentials):
    from auto_clip.api import create_app
    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    job_id = store.submit_uploads(uploads(), snap, pipeline="legacy")
    assert client.get(f"/jobs/{job_id}").json()["status"] == "queued"
    assert client.get(f"/jobs/{job_id}/artifacts/clip.mp4").status_code == 404
    assert asyncio.run(run_job(job_id, store, ops=FakeOps())).status == "succeeded"
    status = client.get(f"/jobs/{job_id}").json()
    assert status["status"] == "succeeded" and status["artifacts"] == ["clip.mp4", "manifest.json"]
    assert client.get(f"/jobs/{job_id}/artifacts/clip.mp4").content.startswith(b"fake output")
    manifest = client.get(f"/jobs/{job_id}/artifacts/manifest.json").json()
    assert manifest["schema_version"] == "2"
    assert manifest["bundle_hash"] == store.get(job_id).bundle.bundle_hash
    assert client.get(f"/jobs/{job_id}/artifacts/clip.srt").status_code == 404
    video = store.artifact_path(job_id, "clip.mp4")
    assert list(video.parent.iterdir()) == [video]
    video.with_suffix(".json").write_text(
        '{"status":"succeeded","clip_hash":"forged"}'
    )
    assert client.get(f"/jobs/{job_id}/artifacts/manifest.json").json() == manifest


def test_moved_video_loses_download_link_but_keeps_history(
    tmp_path, config_data, write_config, credentials,
):
    from auto_clip.api import create_app
    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    job_id = store.submit_uploads(uploads(), snap, pipeline="legacy")
    assert asyncio.run(run_job(job_id, store, ops=FakeOps())).status == "succeeded"
    store.artifact_path(job_id, "clip.mp4").unlink()
    status = client.get(f"/jobs/{job_id}").json()
    assert status["status"] == "succeeded" and "clip.mp4" not in status["artifacts"]
    assert status["actual_duration_ms"] > 0
    assert client.get("/api/history").json()["jobs"][0]["download_url"] is None
    assert client.get(f"/jobs/{job_id}/artifacts/clip.mp4").status_code == 404


def test_retired_job_keeps_only_verified_text_attachments(
    tmp_path, config_data, write_config, credentials,
):
    import hashlib

    from auto_clip.api import create_app
    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    job_id = store.submit_uploads(uploads(), snap, pipeline="legacy")
    assert asyncio.run(run_job(job_id, store, ops=FakeOps())).status == "succeeded"
    subtitle = b"original subtitle"
    manifest = store.get(job_id).manifest
    manifest["files"].append({
        "name": "clip.srt", "path": str(tmp_path / "deliveries" / "clip.srt"),
        "sha256": hashlib.sha256(subtitle).hexdigest(), "size_bytes": len(subtitle),
        "mime_type": "application/x-subrip",
    })
    with store._db() as db:
        db.execute("UPDATE jobs SET manifest_json=? WHERE job_id=?", (json.dumps(manifest), job_id))
        db.execute("INSERT INTO retired_deliveries VALUES(?,?)", (job_id, subtitle))
    endpoint = f"/jobs/{job_id}"
    assert client.get(endpoint).json()["artifacts"] == ["clip.srt", "manifest.json"]
    assert client.get(endpoint + "/artifacts/clip.srt").content == subtitle
    assert client.get(endpoint + "/artifacts/manifest.json").json() == manifest
    assert client.get(endpoint + "/artifacts/clip.mp4").status_code == 404
    assert client.get("/api/history").json()["jobs"][0]["download_url"] is None
    with store._db() as db:
        db.execute("UPDATE retired_deliveries SET subtitle=? WHERE job_id=?", (b"changed", job_id))
    assert client.get(endpoint + "/artifacts/clip.srt").status_code == 404


def test_bad_order_and_oversize_upload_leave_no_job(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.api import create_app
    from auto_clip.jobs.store import JobStore, UploadLimits

    store = JobStore(tmp_path, upload_limits=UploadLimits(per_file_bytes=5, total_bytes=8))
    client = TestClient(
        create_app(store, snapshot_loader=lambda: snapshot(config_data, write_config, credentials))
    )
    assert _upload(client, first=b"1", second=b"2", indices=(2, 1)).status_code == 422
    assert _upload(client, first=b"123456").status_code == 413
    assert store.list_jobs() == ()
    assert not list((tmp_path / "inputs").iterdir())


def test_declared_oversize_upload_is_rejected_before_multipart_parsing(tmp_path):
    from auto_clip.api import create_app
    from auto_clip.jobs.store import JobStore, UploadLimits

    store = JobStore(tmp_path, upload_limits=UploadLimits(per_file_bytes=5, total_bytes=8))
    client = TestClient(create_app(store))
    response = client.post("/jobs", content=b"not multipart", headers={"content-length": "2000000"})
    assert response.status_code == 413
    assert store.list_jobs() == ()


@pytest.mark.parametrize("total_limit", [8, 200_000])
def test_chunked_oversize_upload_stops_receiving_before_full_body(tmp_path, total_limit):
    import httpx

    from auto_clip.api import create_app
    from auto_clip.jobs.store import JobStore, UploadLimits

    store = JobStore(
        tmp_path, upload_limits=UploadLimits(per_file_bytes=5, total_bytes=total_limit)
    )
    metadata = json.dumps(
        {
            "episodes": [
                {"episode_id": "ep-1", "episode_index": 1, "file_index": 0},
                {"episode_id": "ep-2", "episode_index": 2, "file_index": 1},
            ]
        }
    ).encode()
    boundary = b"test-boundary"
    body = (
        b"--"
        + boundary
        + b'\r\nContent-Disposition: form-data; name="metadata"\r\n\r\n'
        + metadata
        + b"\r\n"
        + b"--"
        + boundary
        + b'\r\nContent-Disposition: form-data; name="files"; filename="one.mp4"\r\n'
        + b"Content-Type: video/mp4\r\n\r\n"
        + b"x" * 100_000
        + b"\r\n"
        + b"--"
        + boundary
        + b'\r\nContent-Disposition: form-data; name="files"; filename="two.mp4"\r\n'
        + b"Content-Type: video/mp4\r\n\r\ny\r\n--"
        + boundary
        + b"--\r\n"
    )
    sent = 0

    async def chunks():
        nonlocal sent
        for offset in range(0, len(body), 1024):
            chunk = body[offset : offset + 1024]
            sent += len(chunk)
            yield chunk

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(store)), base_url="http://test"
        ) as client:
            return await client.post(
                "/jobs",
                content=chunks(),
                headers={"content-type": "multipart/form-data; boundary=test-boundary"},
            )

    response = asyncio.run(request())
    assert response.status_code == 413
    assert sent < len(body)
    assert store.list_jobs() == ()


def test_failed_job_and_unknown_name_never_leak_artifacts(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.api import create_app
    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    job_id = store.submit_uploads(uploads(), snap, pipeline="legacy")
    asyncio.run(run_job(job_id, store, ops=FakeOps(review_verdict="fail")))
    assert client.get(f"/jobs/{job_id}").json()["status"] == "no_suitable_clip"
    assert client.get(f"/jobs/{job_id}/artifacts/clip.mp4").status_code == 404
    assert client.get(f"/jobs/{job_id}/artifacts/manifest.json").status_code == 404
    assert client.get(f"/jobs/{job_id}/artifacts/other.mp4").status_code == 404
    assert client.get("/jobs/missing").status_code == 404
