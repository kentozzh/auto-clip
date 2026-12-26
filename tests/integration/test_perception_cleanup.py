import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import pytest

from auto_clip.jobs.perception_cleanup import reclaim_perception
from auto_clip.jobs.store import JobStore


def _job(store, status, batch=None, job_id=None):
    job_id = job_id or uuid4().hex
    scope = batch or job_id
    with store._db() as db:
        db.execute(
            "INSERT INTO jobs(job_id, batch_id, status, bundle_json, snapshot_json, bundle_hash,"
            " config_hash, current_stage, created_at, deadline_at)"
            " VALUES(?,?,?,'{}','{}','bundle','cfg','processing','2026','2026')",
            (job_id, batch, status),
        )
        db.execute("INSERT INTO perception_work(job_id,scope) VALUES(?,?)", (job_id, scope))
        db.execute(
            "INSERT INTO perception_cache(scope,stage,item_key,payload) VALUES(?,'example',?,'{}')",
            (scope, job_id),
        )
    return job_id


def _file(store, job_id, relative="perception/ep/frame.jpg"):
    path = store.root / "work" / job_id / relative
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(b"original")
    return path


def _count(store, table):
    with store._db() as db:
        return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


@pytest.mark.parametrize("active", ["queued", "running", "unknown"])
def test_batch_releases_only_after_all_windows_reach_known_terminal_states(tmp_path, active):
    store = JobStore(tmp_path)
    batch = uuid4().hex
    first = _job(store, "succeeded", batch)
    last = _job(store, active, batch)
    for status in ("processing_failed", "rejected_input", "no_suitable_clip"):
        _job(store, status, batch)
    frame = _file(store, first)
    render = _file(store, first, "renders/clip.mp4")
    unrelated = _job(store, "running")
    other_frame = _file(store, unrelated)

    reclaim_perception(store)
    assert frame.is_file()
    assert _count(store, "perception_cache") == 6
    with store._db() as db:
        db.execute("UPDATE jobs SET status='no_suitable_clip' WHERE job_id=?", (last,))
    reclaim_perception(store, batch)
    reclaim_perception(store)
    assert not frame.parent.parent.exists()
    assert render.read_bytes() == other_frame.read_bytes() == b"original"
    assert _count(store, "perception_cache") == _count(store, "perception_work") == 1


def test_legacy_owner_reclaimed_only_when_last_borrowing_scope_finishes(tmp_path):
    store = JobStore(tmp_path)
    owner = _job(store, "succeeded")
    borrowers = [_job(store, "paused"), _job(store, "queued")]
    frame = _file(store, owner)
    with store._db() as db:
        db.executemany("INSERT INTO perception_pins(scope,job_id) VALUES(?,?)",
                       [(borrower, owner) for borrower in borrowers])
    reclaim_perception(store, owner)
    for borrower in borrowers:
        assert frame.read_bytes() == b"original"
        with store._db() as db:
            db.execute("UPDATE jobs SET status='processing_failed' WHERE job_id=?", (borrower,))
        reclaim_perception(store, borrower)
    assert not frame.exists()
    assert _count(store, "perception_work") == _count(store, "perception_pins") == 0


def test_last_legacy_pin_release_preserves_owner_until_its_own_batch_finishes(tmp_path):
    store = JobStore(tmp_path)
    batch = uuid4().hex
    owner = _job(store, "succeeded", batch)
    _job(store, "paused", batch)
    borrower = _job(store, "processing_failed")
    frame = _file(store, owner)
    with store._db() as db:
        db.execute("INSERT INTO perception_pins(scope,job_id) VALUES(?,?)", (borrower, owner))
    reclaim_perception(store, borrower)
    assert _count(store, "perception_pins") == 0
    assert frame.read_bytes() == b"original"


def test_failed_deletion_leaves_work_for_restart_and_allows_other_writers(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    job = _job(store, "rejected_input")
    frame = _file(store, job)

    def locked(*args, **kwargs):
        with store._db() as db:
            db.execute("PRAGMA busy_timeout=50")
            db.execute("BEGIN IMMEDIATE")
        raise PermissionError("locked temporary media")

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", locked)
        reclaim_perception(store, job)
    assert _count(store, "perception_work") == 1
    assert _count(store, "perception_cache") == 0
    assert frame.exists()
    reclaim_perception(store)
    assert not frame.exists()
    assert _count(store, "perception_work") == 0


def test_two_workers_reclaim_same_folder_concurrently(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    job = _job(store, "succeeded")
    frame = _file(store, job)
    entered = Event()
    resume = Event()
    delete = shutil.rmtree

    def overlap(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert resume.wait(5)
        return delete(*args, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(shutil, "rmtree", overlap)
        first = pool.submit(reclaim_perception, store, job)
        assert entered.wait(5)
        try:
            pool.submit(reclaim_perception, store, job).result(timeout=5)
        finally:
            resume.set()
        first.result(timeout=5)
    assert not frame.exists()
    assert _count(store, "perception_work") == 0


@pytest.mark.parametrize("link_at", ["work", "job", "perception", "nested"])
def test_links_and_junctions_never_traverse_to_external_files(tmp_path, link_at):
    store = JobStore(tmp_path / "managed")
    job = _job(store, "succeeded")
    work = store.root / "work"
    target = work / job / "perception"
    link = {"work": work, "job": work / job, "perception": target, "nested": target / "ep"}[link_at]
    outside = tmp_path / "outside"
    sentinel_dir = outside if link_at == "nested" else outside / target.relative_to(link)
    sentinel = sentinel_dir / "frame"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_bytes(b"private")
    link.parent.mkdir(parents=True, exist_ok=True)
    if link == work:
        link.rmdir()
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        reclaim_perception(store, job)
        assert sentinel.read_bytes() == b"private"
    finally:
        if link.exists():
            if os.name == "nt":
                link.rmdir()
            else:
                link.unlink()


def test_corrupt_job_identifier_cannot_escape_work(tmp_path):
    store = JobStore(tmp_path / "managed")
    outside = store.root / "outside/perception"
    outside.mkdir(parents=True)
    sentinel = outside / "private"
    sentinel.write_bytes(b"private")
    job = _job(store, "succeeded", job_id="../outside")
    reclaim_perception(store, job)
    assert sentinel.read_bytes() == b"private"


def test_global_sweep_finds_late_files_from_expired_worker_and_preserves_unknown_job(tmp_path):
    store = JobStore(tmp_path)
    job = _job(store, "processing_failed")
    reclaim_perception(store, job)
    frame = _file(store, job)
    unknown_frame = _file(store, uuid4().hex)
    reclaim_perception(store)
    assert not frame.exists()
    assert unknown_frame.read_bytes() == b"original"


def test_historical_paused_scope_drops_rebuildable_work_and_keeps_borrowed_media(tmp_path):
    store = JobStore(tmp_path)
    batch = uuid4().hex
    job = _job(store, "paused", batch)
    failed = _job(store, "processing_failed", batch)
    borrower = _job(store, "running")
    frame = _file(store, job)
    clip = _file(store, job, "renders/clip.mp4")
    failed_clip = _file(store, failed, "renders/failed.mp4")
    subtitle = _file(store, job, "subtitles/1/clip.srt")
    other = _file(store, borrower, "renders/clip.mp4")
    with store._db() as db:
        db.execute("INSERT INTO perception_pins VALUES(?,?)", (borrower, job))
        for key, path in [("unfinished", clip), ("other", other)]:
            db.execute("INSERT INTO cache VALUES(?,'output-render','2',?)",
                       (key, json.dumps({"media": {"path": str(path)}})))

    JobStore(tmp_path)
    assert frame.exists() and other.exists()
    assert not any(path.exists() for path in (clip, subtitle, failed_clip))
    assert store.cache_get("output-render", "unfinished") is None
    assert store.cache_get("output-render", "other") is not None
    assert _count(store, "perception_cache") == 1
    with store._db() as db:
        db.execute("UPDATE jobs SET status='succeeded' WHERE job_id=?", (borrower,))
    reclaim_perception(store, borrower)
    assert not frame.exists()
