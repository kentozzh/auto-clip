from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event

import pytest

from auto_clip.jobs.store import EpisodeUpload, JobStore
from tests.integration.test_bundle_job import snapshot, uploads


@pytest.fixture
def config(config_data, write_config, credentials):
    return snapshot(config_data, write_config, credentials)


def test_all_batch_inputs_live_until_last_window_and_stay_gone_on_reuse(tmp_path, config):
    store = JobStore(tmp_path)

    def series():
        return (*uploads(), EpisodeUpload("ep-3", 3, "3.mp4", BytesIO(b"third")))

    batch = store.submit_series(series(), config)
    paths = {e.asset.path for j in store.list_jobs() for e in j.bundle.episodes}
    for job_id in store.pending_job_ids():
        assert all(path.is_file() for path in paths)
        store.finish_failure(store.claim("worker", job_id=job_id), "processing_failed", "error")
    assert not any(path.exists() for path in paths)
    assert store.submit_series(series(), config) == batch
    assert not any(path.exists() for path in paths)


def test_paused_batch_protects_shared_path_until_terminal(tmp_path, config):
    store = JobStore(tmp_path)
    batch = store.submit_series(uploads(), config)
    store.pause_batch(batch)
    job_id = store.submit_uploads(uploads(), config)
    paths = [ep.asset.path for ep in store.get(job_id).bundle.episodes]
    store.finish_failure(store.claim("worker", job_id=job_id), "rejected_input", "invalid")
    assert [path.read_bytes() for path in paths] == [b"first", b"second"]
    store.resume_batch(batch)
    store.finish_failure(store.claim("worker"), "processing_failed", "failed")
    assert not any(path.exists() for path in paths)


def test_submit_while_last_consumer_finishes_keeps_published_paths(tmp_path, config, monkeypatch):
    from auto_clip.jobs import input_cleanup, input_storage

    store = JobStore(tmp_path)
    job = store.submit_uploads(uploads(), config)
    lease = store.claim("worker", job_id=job)
    captured = Event()
    proceed = Event()
    read_original = input_cleanup._hash_input

    def verify(*args):
        result = read_original(*args)
        captured.set()
        assert proceed.wait(10)
        return result

    monkeypatch.setattr(input_cleanup, "_hash_input", verify)
    with ThreadPoolExecutor(1) as pool:
        submitted = pool.submit(store.submit_uploads, uploads(), config, force=True)
        assert captured.wait(10)
        store.finish_failure(lease, "processing_failed", "failure")
        assert not store.get(job).bundle.episodes[0].asset.path.exists()
        proceed.set()
        updated = store.get(submitted.result())
    for ep in updated.bundle.episodes:
        assert input_storage.inspect_input(tmp_path / "inputs", ep.asset.path)[0] == ep.asset.sha256
    store.finish_failure(store.claim("worker", job_id=updated.job_id), "processing_failed", "done")
    assert not updated.bundle.episodes[0].asset.path.exists()


def test_sweep_cleans_abandoned_files_and_skips_active_stage_and_unknown_files(tmp_path):
    import os

    from auto_clip.jobs.input_cleanup import reclaim_inputs, upload_stage

    store = JobStore(tmp_path)
    abandoned = tmp_path / ".incoming" / "upload-crashed"
    abandoned.mkdir()
    (abandoned / ".upload-lock").touch()
    (abandoned / "0001.mp4").write_bytes(b"interrupted")
    folder = tmp_path / "inputs" / ("a" * 64)
    folder.mkdir()
    source = folder / "0001.mp4"
    source.write_bytes(b"unregistered source")
    orphan_link = folder / (".input-link-" + "f" * 32 + ".tmp")
    os.link(source, orphan_link)
    keep = folder / "notes.txt"
    keep.write_text("keep")
    with upload_stage(store) as active:
        (active / "0001.mp4").write_bytes(b"in progress")
        reclaim_inputs(store)
        assert (active / "0001.mp4").read_bytes() == b"in progress"
    assert not abandoned.exists()
    assert not source.exists() and not orphan_link.exists()
    assert keep.read_text() == "keep"
