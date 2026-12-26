"""Exercise the historical source maintenance command against temporary job stores."""

import hashlib
import json
import os

from auto_clip.cli import main
from auto_clip.jobs.store import JobStore


def source(store, folder, name, content=b"shared"):
    path = store.root / "inputs" / (folder * 64) / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(content)
    return path


def episode(path, content=b"shared"):
    return {"episode_id": path.stem, "episode_index": int(path.stem), "asset": {
        "asset_id": path.stem, "original_name": path.name, "path": str(path),
        "sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content),
    }}


def record(store, name, status, episodes):
    with store._db() as db:
        db.execute(
            "INSERT INTO jobs(job_id,bundle_json,snapshot_json,bundle_hash,config_hash,"
            "status,current_stage,created_at,deadline_at) VALUES(?,?,'{}','b','c',?,'render',"
            "'2026-01-01','2026-01-02')",
            (name, json.dumps({"episodes": episodes}), status),
        )


def jobs(store):
    with store._db() as db:
        return [tuple(row) for row in db.execute("SELECT * FROM jobs ORDER BY job_id")]


def run(root, capsys):
    code = main(["deduplicate-inputs", "--data-dir", str(root)])
    output = capsys.readouterr()
    return code, json.loads(output.out), output.err


def test_backfill_links_active_paused_and_unrecorded_inputs_and_can_run_twice(tmp_path, capsys):
    store = JobStore(tmp_path)
    running = source(store, "a", "0001.mp4")
    paused = source(store, "b", "0002.mov")
    unrecorded = source(store, "c", "0003.mp4")
    unknown = source(store, "a", "other.mp4")
    record(store, "running", "running", [episode(running)])
    record(store, "paused", "paused", [episode(paused)])
    before = jobs(store)

    code, result, errors = run(tmp_path, capsys)
    assert (code, errors) == (0, "")
    assert result == {"files": 3, "linked": 2, "reclaimed_bytes": 12, "issues": 0}
    assert running.samefile(paused) and running.samefile(unrecorded)
    assert not unknown.samefile(running)
    assert [p.read_bytes() for p in (paused, running, unrecorded)] == [b"shared"] * 3
    assert jobs(store) == before
    assert run(tmp_path, capsys)[1] == {"files": 3, "linked": 0, "reclaimed_bytes": 0, "issues": 0}


def test_backfill_reports_every_bad_path_preserving_files_and_continues(tmp_path, capsys):
    store = JobStore(tmp_path)
    good = source(store, "a", "0001.mp4")
    same = source(store, "b", "0001.mp4")
    corrupted = source(store, "c", "0002.mov", b"broken")
    conflict = source(store, "d", "0003.mp4")
    missing = conflict.with_name("0004.mov")
    outside = tmp_path / "0050.mp4"
    outside.write_bytes(b"shared")
    record(store, "first", "running", [episode(conflict)])
    record(store, "second", "paused", [episode(conflict, b"wrong!"), episode(missing)])
    record(store, "third", "succeeded", [episode(corrupted), episode(outside)])

    code, result, errors = run(tmp_path, capsys)
    assert code != 0 and result["issues"] >= 4
    assert result["reclaimed_bytes"] == 6 and good.samefile(same)
    for path in (conflict, missing, corrupted, outside):
        assert str(path) in errors
    assert not conflict.samefile(good) and not outside.samefile(good)
    assert corrupted.read_bytes() == b"broken" and not missing.exists()


def test_command_rejects_unknown_data_directory_without_creating_it(tmp_path, capsys):
    directory = tmp_path / "typo"
    assert main(["deduplicate-inputs", "--data-dir", str(directory)]) != 0
    assert not directory.exists()


def test_missing_sources_are_expected_only_after_entire_scope_finishes(tmp_path, capsys):
    store = JobStore(tmp_path)
    retired = store.root / "inputs" / ("a" * 64) / "0001.mp4"
    needed = store.root / "inputs" / ("b" * 64) / "0001.mp4"
    present = source(store, "c", "0002.mp4")
    record(store, "done", "succeeded", [episode(retired)])
    record(store, "window1", "processing_failed", [episode(needed)])
    record(store, "window2", "paused", [episode(present)])
    with store._db() as db:
        db.execute("UPDATE jobs SET batch_id='batch' WHERE job_id LIKE 'window%'")
    code, result, errors = run(tmp_path, capsys)
    assert code != 0 and result["issues"] == 1
    assert str(needed) in errors and str(retired) not in errors


def test_empty_orphaned_inputs_are_reported_and_remain_independent(tmp_path, capsys):
    store = JobStore(tmp_path)
    first = source(store, "a", "10000.mp4", b"")
    second = source(store, "b", "10001.mov", b"")
    code, result, errors = run(tmp_path, capsys)
    assert code != 0 and result["issues"] == 2
    assert str(first) in errors and str(second) in errors
    assert not first.samefile(second)


def test_malformed_job_metadata_reports_job_and_skips_affected_path(tmp_path, capsys):
    store = JobStore(tmp_path)
    bad = source(store, "a", "0001.mp4")
    healthy = source(store, "b", "0001.mov")
    asset = episode(bad)
    asset["asset"]["size_bytes"] = True
    record(store, "bad-size", "paused", [asset])
    record(store, "truncated", "running", [])
    with store._db() as db:
        db.execute("UPDATE jobs SET bundle_json='{' WHERE job_id='truncated'")
    code, result, errors = run(tmp_path, capsys)
    assert code != 0 and result["issues"] == 2
    assert "truncated" in errors and "bad-size" in errors and str(bad) in errors
    assert not bad.samefile(healthy)


def test_backfill_rejects_linked_bundle_directories(tmp_path, capsys):
    root = tmp_path / "data"
    store = JobStore(root)
    good = source(store, "a", "0001.mp4")
    outside = tmp_path / "outside"
    outside.mkdir()
    external = outside / "0001.mp4"
    external.write_bytes(b"shared")
    linked_folder = root / "inputs" / ("b" * 64)
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(outside), str(linked_folder))
    else:
        linked_folder.symlink_to(outside, target_is_directory=True)

    code, result, errors = run(root, capsys)
    assert code != 0 and str(linked_folder) in errors
    assert result["files"] == 1 and result["linked"] == 0
    assert external.read_bytes() == b"shared" and not external.samefile(good)
