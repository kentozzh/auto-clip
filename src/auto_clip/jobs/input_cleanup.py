"""Release managed uploads after every scope using their paths has finished."""

from __future__ import annotations

import errno
import logging
import os
import re
import sqlite3
import stat
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from auto_clip.jobs.input_storage import (
    _Changed,
    _hash_input,
    _regular_stat,
    is_managed_input,
    share_inputs,
)

if TYPE_CHECKING:
    from auto_clip.jobs.store import JobStore

_LOG = logging.getLogger(__name__)
_TERMINAL = "('succeeded','processing_failed','rejected_input','no_suitable_clip')"
ACTIVE_INPUT_SCOPES = (
    f"SELECT DISTINCT COALESCE(batch_id,job_id) FROM jobs WHERE status NOT IN {_TERMINAL}"
)


def _plain(path: Path, *, directory: bool) -> bool:
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    return kind(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


@contextmanager
def upload_stage(store: JobStore):
    """A crash releases this process lock, even during a large streaming upload."""
    incoming = store.root / ".incoming"
    with store._db() as db:
        db.execute("BEGIN IMMEDIATE")
        if not _plain(incoming, directory=True):
            raise ValueError("unexpected upload staging directory")
        temporary = TemporaryDirectory(prefix="upload-", dir=incoming)
        stage = Path(temporary.name)
        lease = sqlite3.connect(stage / ".upload-lock")
        lease.execute("BEGIN EXCLUSIVE")
    try:
        yield stage
    finally:
        with store._db() as db:
            db.execute("BEGIN IMMEDIATE")
            lease.close()
            temporary.cleanup()


@contextmanager
def publish_upload(store: JobStore, staged, staged_stats):
    """Commit source paths and their consuming jobs in one SQLite writer transaction."""
    root = store.root / "inputs"
    directory = root / staged.bundle_hash
    verified = {}
    installed = []
    while True:
        pending = []
        paths = []
        with store._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if not _plain(root, directory=True) or (
                os.path.lexists(directory) and not _plain(directory, directory=True)
            ):
                raise ValueError("unexpected stored bundle directory")
            for episode in staged.episodes:
                asset = episode.asset
                path = directory / asset.path.name
                alternate = path.with_suffix(".mov" if path.suffix == ".mp4" else ".mp4")
                if not os.path.lexists(path) and os.path.lexists(alternate):
                    path = alternate
                paths.append(path)
                if os.path.lexists(path):
                    info = _regular_stat(root, path)
                    previous = verified.get(path)
                    if not previous or not os.path.samestat(previous, info) or (
                        previous.st_size, previous.st_mtime_ns
                    ) != (info.st_size, info.st_mtime_ns):
                        pending.append((path, asset))
            if not pending:
                episodes = tuple(
                    ep.model_copy(update={"asset": ep.asset.model_copy(update={"path": path})})
                    for ep, path in zip(staged.episodes, paths, strict=True)
                )
                yield db, staged.model_copy(update={"episodes": episodes})
                # A reused job already owns its inputs. Discard this incoming copy,
                # including when the original job finished and its sources were retired.
                if db.total_changes:
                    directory.mkdir(exist_ok=True)
                    for ep, path in zip(staged.episodes, paths, strict=True):
                        if not os.path.lexists(path):
                            os.replace(ep.asset.path, path)
                            installed.append((path, ep.asset.sha256, ep.asset.size_bytes))
                break
        # Hash existing originals outside the job writer lock. The next iteration
        # checks their identities again before publishing references to them.
        for path, asset in pending:
            try:
                digest, info = _hash_input(root, path)
            except (FileNotFoundError, _Changed):
                continue
            if digest != asset.sha256 or info.st_size != asset.size_bytes:
                raise ValueError("stored bundle content differs")
            verified[path] = info
    if installed:
        result = share_inputs(
            store, installed, verified_uploads={p: staged_stats[p.name] for p, _, _ in installed},
        )
        for path, reason in result.deferred.items():
            _LOG.warning("Input deduplication deferred for %s: %s", path, reason)


def _remove_abandoned_stages(incoming: Path) -> None:
    if not _plain(incoming, directory=True):
        return
    for stage in incoming.glob("upload-*"):
        lock = stage / ".upload-lock"
        if not _plain(stage, directory=True) or not lock.exists() or not _plain(lock, directory=False):
            continue
        try:
            with closing(sqlite3.connect(lock, timeout=0)) as lease:
                lease.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            continue
        for path in stage.iterdir():
            if re.fullmatch(r"[0-9]+\.(mp4|mov)", path.name) and _plain(path, directory=False):
                path.unlink()
        if set(stage.iterdir()) == {lock}:
            lock.unlink()
            stage.rmdir()


def _active_paths(db: sqlite3.Connection) -> set[Path]:
    rows = db.execute(f"""
        WITH active(scope) AS ({ACTIVE_INPUT_SCOPES})
        SELECT DISTINCT json_extract(ep.value,'$.asset.path')
        FROM active JOIN jobs j ON COALESCE(j.batch_id,j.job_id)=active.scope
        JOIN json_each(j.bundle_json,'$.episodes') ep
    """)
    return {Path(row[0]) for row in rows}


def _release_directory(db: sqlite3.Connection, root: Path, directory: Path, active: set[Path]):
    if not re.fullmatch("[0-9a-f]{64}", directory.name) or not _plain(directory, directory=True):
        return
    for path in directory.iterdir():
        if re.fullmatch(r"\.input-link-[0-9a-f]{32}\.tmp", path.name):
            # share_inputs creates and replaces this temporary hard link while
            # holding the same writer lock. Any remaining entry is abandoned.
            if _plain(path, directory=False):
                path.unlink()
            continue
        if path in active or not is_managed_input(root, path):
            continue
        try:
            _regular_stat(root, path)
            path.unlink()
            db.execute("DELETE FROM input_content WHERE relative_path=?",
                       (path.relative_to(root).as_posix(),))
        except (ValueError, OSError) as exc:
            _LOG.warning("Deferred input cleanup for %s: %s", path, exc)
    try:
        directory.rmdir()
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


def reclaim_inputs(store: JobStore, scope: str | None = None) -> None:
    """Serialize live-reference checks and unlinks with publication of new job rows."""
    root = store.root / "inputs"
    try:
        with store._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if scope is not None:
                if db.execute(
                    f"SELECT 1 FROM jobs WHERE COALESCE(batch_id,job_id)=? AND status NOT IN "
                    f"{_TERMINAL} LIMIT 1", (scope,),
                ).fetchone():
                    return
                directories = {Path(row[0]).parent for row in db.execute("""
                    SELECT DISTINCT json_extract(ep.value,'$.asset.path') FROM jobs,
                    json_each(jobs.bundle_json,'$.episodes') ep WHERE COALESCE(batch_id,job_id)=?
                """, (scope,))}
            else:
                _remove_abandoned_stages(store.root / ".incoming")
                if not _plain(root, directory=True):
                    return
                directories = set(root.iterdir())
            active = _active_paths(db)
            if not _plain(root, directory=True):
                return
            for directory in directories:
                if directory.parent != root or not os.path.lexists(directory):
                    continue
                _release_directory(db, root, directory, active)
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        _LOG.warning("Deferred input cleanup: %s", exc)
