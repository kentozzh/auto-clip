"""Share immutable episode originals across bundles without changing any public path."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import stat
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from auto_clip.jobs.store import JobStore


@dataclass
class InputShareResult:
    linked: int = 0
    reclaimed_bytes: int = 0
    deferred: dict[Path, str] = field(default_factory=dict)


class _Changed(OSError):
    """Another caller published a file or a new representative during verification."""


def is_managed_input(inputs: Path, path: Path) -> bool:
    try:
        parts = path.relative_to(inputs).parts
    except ValueError:
        return False
    return (
        len(parts) == 2
        and re.fullmatch("[0-9a-f]{64}", parts[0]) is not None
        and re.fullmatch(r"[0-9]+\.(mp4|mov)", parts[1]) is not None
    )


def _regular_stat(inputs: Path, path: Path) -> os.stat_result:
    if not is_managed_input(inputs, path):
        raise ValueError(f"unmanaged input path: {path}")
    for item in (inputs, path.parent, path):
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"refusing linked input path: {item}")
        valid_type = stat.S_ISREG if item == path else stat.S_ISDIR
        if not valid_type(info.st_mode):
            raise ValueError(f"unexpected input file type: {item}")
    return info


def _unchanged(before: os.stat_result, current: os.stat_result) -> None:
    if (
        not before.st_ino
        or not os.path.samestat(before, current)
        or before.st_size != current.st_size
        or before.st_mtime_ns != current.st_mtime_ns
    ):
        raise _Changed("input changed during verification")


def _hash_input(inputs: Path, path: Path) -> tuple[str, os.stat_result]:
    before = _regular_stat(inputs, path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        _unchanged(before, os.fstat(stream.fileno()))
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
        _unchanged(before, os.fstat(stream.fileno()))
    _unchanged(before, _regular_stat(inputs, path))
    return digest.hexdigest(), before


def inspect_input(inputs: Path, path: Path) -> tuple[str, int]:
    """Read an unmanaged-by-the-index episode after checking its path and file identity."""
    digest, info = _hash_input(inputs, path)
    return digest, info.st_size


def _verify(
    inputs: Path,
    path: Path,
    digest: str,
    size: int,
    upload: os.stat_result | None = None,
) -> os.stat_result:
    if upload is not None and upload.st_size == size:
        current = _regular_stat(inputs, path)
        try:
            _unchanged(upload, current)
            return current
        except _Changed:
            # A concurrent migration can publish an identical hard link at this name.
            pass
    actual, info = _hash_input(inputs, path)
    if actual != digest or info.st_size != size:
        raise ValueError(f"content differs from expected SHA-256 or size: {path}")
    return info


def _representative(db: sqlite3.Connection, digest: str) -> str | None:
    row = db.execute("SELECT relative_path FROM input_content WHERE sha256=?", (digest,)).fetchone()
    return row[0] if row else None


def _link_verified(
    inputs: Path, source: Path, target: Path, owner: os.stat_result, previous: os.stat_result
) -> tuple[int, int]:
    current = _regular_stat(inputs, target)
    _unchanged(owner, _regular_stat(inputs, source))
    if os.path.samestat(owner, current):
        _unchanged(owner, current)
        return 0, 0
    _unchanged(previous, current)
    temporary = target.with_name(f".input-link-{uuid4().hex}.tmp")
    os.link(source, temporary)
    try:
        _unchanged(owner, temporary.lstat())
        current = _regular_stat(inputs, target)
        _unchanged(previous, current)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return 1, current.st_size if current.st_nlink == 1 else 0


def _share_one(
    store: JobStore,
    path: Path,
    digest: str,
    size: int,
    upload: os.stat_result | None,
    result: InputShareResult,
) -> None:
    inputs = store.root / "inputs"
    target = _verify(inputs, path, digest, size, upload)
    relative = path.relative_to(inputs).as_posix()
    with store._db() as db:
        recorded = _representative(db, digest)
        if recorded == relative:
            return
        owner = None
        stale = None
        if recorded is not None:
            source = inputs / recorded
            try:
                if Path(recorded).is_absolute() or not is_managed_input(inputs, source):
                    raise ValueError("invalid representative path in index")
                current = _regular_stat(inputs, source)
                if os.path.samestat(target, current):
                    _unchanged(target, current)
                    _unchanged(target, _regular_stat(inputs, path))
                    return
                owner = _verify(inputs, source, digest, size)
            except (ValueError, FileNotFoundError, NotADirectoryError) as error:
                stale = str(error)

        # Only the index change or the final stat/link/rename sequence is serialized.
        # Holding this transaction across hashing would block unrelated job writers.
        db.execute("BEGIN IMMEDIATE")
        if recorded != _representative(db, digest):
            raise _Changed("another caller registered this content")
        if owner is None:
            _unchanged(target, _regular_stat(inputs, path))
            db.execute(
                "INSERT INTO input_content(sha256,relative_path) VALUES(?,?) "
                "ON CONFLICT(sha256) DO UPDATE SET relative_path=excluded.relative_path",
                (digest, relative),
            )
            if stale is not None:
                result.deferred[source if is_managed_input(inputs, source) else path] = stale
        else:
            linked, reclaimed = _link_verified(inputs, source, path, owner, target)
            result.linked += linked
            result.reclaimed_bytes += reclaimed


def share_inputs(
    store: JobStore,
    entries: Iterable[tuple[Path, str, int]],
    *,
    verified_uploads: dict[Path, os.stat_result] | None = None,
) -> InputShareResult:
    """Coalesce originals. Upload proofs come from privately staged files hashed on write."""
    result = InputShareResult()
    for path, digest, size in entries:
        upload = verified_uploads.get(path) if verified_uploads else None
        for attempt in range(5):
            try:
                _share_one(store, path, digest, size, upload, result)
                break
            except (OSError, ValueError) as error:
                contention = isinstance(error, _Changed) or getattr(error, "winerror", 0) in (5, 32)
                if contention and attempt < 4:
                    time.sleep(0.01 * (attempt + 1))
                    continue
                result.deferred[path] = str(error)
                break
    return result
