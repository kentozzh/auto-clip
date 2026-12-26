import hashlib
import json
import os
from pathlib import Path

import pytest

from auto_clip.jobs.store import JobStore
from tests.integration.test_bundle_job import snapshot, uploads


@pytest.fixture
def history(tmp_path, config_data, write_config, credentials):
    store = JobStore(tmp_path / "data")
    config = snapshot(config_data, write_config, credentials)
    results = []
    for index in range(3):
        job = store.get(store.submit_uploads(uploads(), config, force=True))
        video = f"finished {index}".encode()
        subtitle = None if index == 2 else f"subtitle {index}".encode()
        with store._db() as db:
            visible = store._export_path(db, job, ("ep-1", "ep-2"))
        legacy = store.root / "deliveries" / job.job_id / ("1-" + "c" * 32)
        legacy.mkdir(parents=True)
        files = []
        for name, body in (("clip.mp4", video), ("clip.srt", subtitle)):
            if body is None:
                continue
            source = legacy / name
            source.write_bytes(body)
            files.append({"name": name, "path": str(source), "sha256": hashlib.sha256(body).hexdigest(),
                          "size_bytes": len(body)})
        manifest = {"job_id": job.job_id, "status": "succeeded", "clip_hash": files[0]["sha256"],
                    "used_episode_ids": ["ep-1", "ep-2"], "files": files}
        (legacy / "manifest.json").write_text(json.dumps(manifest))
        with store._db() as db:
            db.execute("UPDATE jobs SET status='succeeded',manifest_json=? WHERE job_id=?",
                       (json.dumps(manifest), job.job_id))
        render = store.root / "work" / job.job_id / "renders" / ("candidate-" + "a"*24 + "-attempt-1.mp4")
        render.parent.mkdir(parents=True)
        os.link(legacy / "clip.mp4", render)
        if index == 0:
            visible.parent.mkdir()
            visible.write_bytes(video)
        results.append((job.job_id, visible, legacy, render, subtitle))
    return store, results


def test_keeps_only_existing_exports_and_retry_preserves_archived_subtitles(history):
    from scripts.migrate_historical_deliveries import migrate

    store, entries = history
    report = migrate(store.root, 1, 3)
    assert all(legacy.exists() for _, _, legacy, _, _ in entries)
    assert report["retired"] == 2
    for _ in range(2):
        migrate(store.root, 1, 3, apply=True, keep_sha256=report["keep_sha256"])
    with store._db() as db:
        archived = dict(db.execute("SELECT job_id, subtitle FROM retired_deliveries"))
    assert archived == {job: srt for job, _, _, _, srt in entries[1:]}
    job, visible, _, _, subtitle = entries[0]
    assert visible.with_suffix(".srt").read_bytes() == subtitle
    assert json.loads(visible.with_suffix(".json").read_bytes()) == store.get(job).manifest
    assert Path(store.get(job).manifest["files"][0]["path"]) == visible
    assert list(store.finished_root.rglob("*.mp4")) == [visible]
    assert all(not legacy.exists() and not render.exists() for _, _, legacy, render, _ in entries)
    visible.with_suffix(".srt").unlink()
    visible.with_suffix(".json").unlink()
    migrate(store.root, 1, 3, apply=True, keep_sha256=report["keep_sha256"])
    assert list(visible.parent.iterdir()) == [visible]


def test_migration_fails_closed_before_erasing_anything(history):
    from scripts.migrate_historical_deliveries import migrate

    store, entries = history
    signature = migrate(store.root, 1, 3)["keep_sha256"]
    entries[-1][3].write_bytes(b"corrupt media")
    with pytest.raises(ValueError):
        migrate(store.root, 1, 3, apply=True, keep_sha256=signature)
    assert all(legacy.is_dir() and render.exists() for _, _, legacy, render, _ in entries)
    assert not entries[0][1].with_suffix(".json").exists()


def test_interrupted_unlink_can_resume_after_database_commit(history, monkeypatch):
    from scripts.migrate_historical_deliveries import migrate

    store, entries = history
    signature = migrate(store.root, 1, 3)["keep_sha256"]
    original = Path.unlink
    broken = entries[1][2] / "manifest.json"

    def interrupted(path, *args, **kwargs):
        if path == broken:
            raise PermissionError("open file")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupted)
        with pytest.raises(PermissionError):
            migrate(store.root, 1, 3, apply=True, keep_sha256=signature)
    migrate(store.root, 1, 3, apply=True, keep_sha256=signature)
    assert not list((store.root / "deliveries").iterdir())
    assert entries[0][1].is_file()
