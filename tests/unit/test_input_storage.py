import errno
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from auto_clip.jobs import input_storage
from auto_clip.jobs.store import JobStore


@pytest.fixture
def store(tmp_path):
    return JobStore(tmp_path)


def episode(store, index, content=b"real episode"):
    path = store.root / "inputs" / f"{index:064x}" / "0001.mp4"
    path.parent.mkdir()
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest(), len(content)


def test_links_verified_content_and_idempotent_accounting(store):
    a, b, c = [episode(store, i) for i in range(3)]
    b[0].unlink()
    os.link(c[0], b[0])
    report = input_storage.share_inputs(store, [a, b, c])
    assert report.linked == 2
    assert report.reclaimed_bytes == a[2]
    assert report.deferred == {}
    assert a[0].samefile(b[0]) and a[0].samefile(c[0])
    repeat = input_storage.share_inputs(store, [a, b, c])
    assert (repeat.linked, repeat.reclaimed_bytes, repeat.deferred) == (0, 0, {})
    with store._db() as db:
        assert db.execute("SELECT relative_path FROM input_content").fetchone()[0] == (
            a[0].relative_to(store.root / "inputs").as_posix()
        )


def test_corrupt_target_survives_and_bad_representative_is_superseded(store):
    original, damaged, good, duplicate = [episode(store, i) for i in range(4)]
    input_storage.share_inputs(store, [original])
    damaged[0].write_bytes(b"fake episode")
    report = input_storage.share_inputs(store, [damaged])
    assert damaged[0] in report.deferred
    assert damaged[0].read_bytes() == b"fake episode"
    original[0].write_bytes(b"fake episode")
    report = input_storage.share_inputs(store, [good, duplicate])
    assert original[0] in report.deferred
    assert good[0].samefile(duplicate[0])
    assert original[0].read_bytes() == b"fake episode"


def test_missing_representative_recovers(store):
    original, good, duplicate = [episode(store, i) for i in range(3)]
    input_storage.share_inputs(store, [original])
    original[0].unlink()
    report = input_storage.share_inputs(store, [good, duplicate])
    assert report.linked == 1
    assert original[0] in report.deferred
    assert good[0].samefile(duplicate[0])


@pytest.mark.parametrize("operation", ["link", "replace"])
def test_filesystem_failure_keeps_private_copy_and_can_retry(store, monkeypatch, operation):
    original, duplicate = [episode(store, i) for i in range(2)]

    def unavailable(*args, **kwargs):
        if operation == "link":
            raise OSError(errno.ENOTSUP, "unsupported filesystem")
        raise PermissionError(errno.EACCES, "reader holds file")

    with monkeypatch.context() as patch:
        patch.setattr(os, operation, unavailable)
        report = input_storage.share_inputs(store, [original, duplicate])
    assert report.linked == report.reclaimed_bytes == 0
    assert duplicate[0] in report.deferred
    assert list(duplicate[0].parent.iterdir()) == [duplicate[0]]
    assert duplicate[0].read_bytes() == b"real episode"
    assert not original[0].samefile(duplicate[0])
    assert input_storage.share_inputs(store, [duplicate]).linked == 1


def test_racing_registrations_and_duplicate_destination_have_exact_accounting(store):
    entries = [episode(store, i) for i in range(5)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda item: input_storage.share_inputs(store, [item]), entries * 4)
        )
    assert all(not result.deferred for result in results)
    assert sum(result.linked for result in results) == 4
    assert sum(result.reclaimed_bytes for result in results) == 4 * entries[0][2]
    for entry in entries:
        assert entries[0][0].samefile(entry[0])
        assert list(entry[0].parent.iterdir()) == [entry[0]]


def test_inspection_rejects_unmanaged_paths_and_links(store, tmp_path):
    target = tmp_path / "external.mp4"
    target.write_bytes(b"private")
    root = store.root / "inputs"
    path, _, _ = episode(store, 0)
    with pytest.raises(ValueError):
        input_storage.inspect_input(root, target)
    assert input_storage.inspect_input(root, path) == (
        hashlib.sha256(b"real episode").hexdigest(),
        12,
    )
    linked_dir = root / ("f" * 64)
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(tmp_path), str(linked_dir))
    else:
        linked_dir.symlink_to(tmp_path, target_is_directory=True)
    try:
        (tmp_path / "0001.mp4").write_bytes(b"private")
        with pytest.raises(ValueError):
            input_storage.inspect_input(root, linked_dir / "0001.mp4")
    finally:
        linked_dir.rmdir() if os.name == "nt" else linked_dir.unlink()


def test_destination_replaced_between_verification_and_rename_is_preserved(store, monkeypatch):
    original, duplicate = [episode(store, i) for i in range(2)]
    replacement = store.root / "incoming.mp4"
    replacement.write_bytes(b"fake episode")
    real_link = os.link

    def race(src, dst):
        real_link(src, dst)
        os.replace(replacement, duplicate[0])

    monkeypatch.setattr(os, "link", race)
    result = input_storage.share_inputs(store, [original, duplicate])
    assert duplicate[0] in result.deferred
    assert (result.linked, result.reclaimed_bytes) == (0, 0)
    assert duplicate[0].read_bytes() == b"fake episode"


def test_trusted_uploaded_inode_avoids_a_second_full_read(store, monkeypatch):
    original = episode(store, 0)
    checked = {original[0]: original[0].stat()}
    with monkeypatch.context() as patch:

        def deny_read(*args, **kwargs):
            raise AssertionError("fresh upload has already been hashed")

        patch.setattr(Path, "open", deny_read)
        result = input_storage.share_inputs(store, [original], verified_uploads=checked)
    assert result.deferred == {}
    with store._db() as db:
        assert db.execute("SELECT sha256 FROM input_content").fetchone()[0] == original[1]


def test_stale_upload_identity_cannot_admit_wrong_bytes(store):
    original, candidate = [episode(store, i) for i in range(2)]
    checked = {candidate[0]: candidate[0].stat()}
    changed = store.root / "changed.mp4"
    changed.write_bytes(b"fake episode")
    os.replace(changed, candidate[0])
    result = input_storage.share_inputs(store, [original, candidate], verified_uploads=checked)
    assert candidate[0] in result.deferred
    assert candidate[0].read_bytes() == b"fake episode"
