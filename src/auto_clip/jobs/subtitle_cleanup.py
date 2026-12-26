"""Reclaim terminal render work and verified work subtitles after commit."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auto_clip.jobs.store import JobStore

_LOG = logging.getLogger(__name__)
_TERMINAL = "('succeeded','rejected_input','processing_failed','no_suitable_clip')"


def file_identity(path: Path) -> list[int]:
    info = path.lstat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def remove_owned_file(path: Path, identity: list[int], digest: str) -> None:
    if path.resolve() != path or not path.is_file() or file_identity(path) != identity:
        return
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            return
    if file_identity(path) == identity:
        path.unlink(missing_ok=True)


def _remove_delivered_copy(root: Path, row: sqlite3.Row) -> None:
    job, epoch, name = row["job_id"], row["epoch"], row["filename"]
    if not re.fullmatch(r"[0-9a-f]{32}", job) or not re.fullmatch(
        r"candidate-[0-9a-f]{24}-v[0-9]+\.srt", name
    ):
        raise ValueError("invalid work subtitle name")
    directory = root / "work" / job / "subtitles" / str(epoch)
    source = directory / name
    try:
        resolved = source.resolve(strict=True)
    except FileNotFoundError:
        return
    if resolved != source or not source.is_file():
        raise ValueError("unexpected work subtitle path")

    expected = row["sha256"] or next(
        (f["sha256"] for f in json.loads(row["manifest_json"])["files"] if f["name"] == "clip.srt"), None
    )
    if not expected:
        raise ValueError("missing verified work subtitle hash")
    with source.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"subtitle differs from delivery manifest: {source}")
    current = source.lstat()
    if not os.path.samestat(before, current) or before.st_mtime_ns != current.st_mtime_ns:
        raise ValueError(f"subtitle changed while checking delivery: {source}")
    source.unlink(missing_ok=True)
    for parent in (directory, directory.parent):
        try:
            parent.rmdir()
        except OSError as error:
            if error.errno not in {errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST}:
                raise


def _remove_render_work(store: JobStore, job: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{32}", job):
        raise ValueError("invalid render owner")
    renders = store.root / "work" / job / "renders"
    if renders.resolve() != renders:
        raise ValueError("unexpected render directory")
    if renders.is_dir():
        shutil.rmtree(renders)


def _clean_publication(store: JobStore, db: sqlite3.Connection, job: str, folder: str | None,
                       *, published: bool) -> None:
    if folder is None:
        return
    if not re.fullmatch(r"[0-9a-f]{32}", job):
        raise ValueError("invalid publication owner")
    parent = store.finished_root / folder
    if parent.parent != store.finished_root or parent.resolve() != parent:
        raise ValueError("unexpected delivery folder")
    for stage in parent.glob(f".delivery-{job}-*"):
        if not re.fullmatch(rf"\.delivery-{job}-[a-z0-9_]{{8}}", stage.name):
            continue
        if stage.resolve() != stage or not stage.is_dir():
            raise ValueError("unexpected delivery staging path")
        # Older publishers also staged SRT and JSON here. Touch only recognized files.
        for name in ("clip.mp4", "clip.srt", "manifest.json"):
            (stage / name).unlink(missing_ok=True)
        stage.rmdir()
    if not published:
        checkpoint = db.execute(
            "SELECT payload FROM checkpoints WHERE job_id=? AND stage='delivery' AND item_key='installing'",
            (job,),
        ).fetchone()
        for name, record in (json.loads(checkpoint[0]) if checkpoint else {}).items():
            if Path(name).name == name and Path(name).suffix in {".mp4", ".srt", ".json"}:
                remove_owned_file(parent / name, record["identity"], record["sha256"])
    db.execute(
        "DELETE FROM checkpoints WHERE job_id=? AND stage='delivery' "
        "AND item_key IN ('prepared','installing')", (job,),
    )


def reclaim_paused_publications(store: JobStore, db: sqlite3.Connection, batch: str) -> None:
    """The caller holds the writer lock from the pause decision until cleanup finishes."""
    for row in db.execute(
        "SELECT j.job_id,f.folder FROM jobs j JOIN delivery_folders f ON f.submission=j.batch_id "
        "WHERE j.status='paused' AND j.batch_id=?", (batch,),
    ).fetchall():
        try:
            _clean_publication(store, db, row["job_id"], row["folder"], published=False)
        except (OSError, ValueError) as error:
            _LOG.warning("Deferred paused publication cleanup for %s: %s", row["job_id"], error)


def reclaim_subtitles(store: JobStore, job_id: str | None = None) -> None:
    query = """SELECT s.*, j.manifest_json FROM subtitle_cleanup s JOIN jobs j
               ON j.job_id=s.job_id AND j.epoch=s.epoch WHERE j.status='succeeded'"""
    try:
        if job_id is None:
            # A cancelled native worker may create its epoch directory after the job
            # finished. Earlier installations stored shared renders flat and are
            # deliberately left to the historical migration.
            late = []
            work = store.root / "work"
            if work.resolve() == work:
                for owner in work.iterdir():
                    if not re.fullmatch(r"[0-9a-f]{32}", owner.name):
                        continue
                    renders = owner / "renders"
                    if renders.resolve() == renders and any(renders.glob("epoch-[0-9]*")):
                        late.append((owner.name,))
            if late:
                with store._db() as db:
                    db.executemany(
                        "INSERT OR IGNORE INTO render_cleanup(job_id,epoch) "
                        f"SELECT job_id,epoch FROM jobs WHERE job_id=? AND status IN {_TERMINAL}",
                        late,
                    )
        with store._db() as db:
            rows = db.execute(query + " AND s.job_id=?", (job_id,)) if job_id else db.execute(query)
            pending = rows.fetchall()
            renders = db.execute(
                "SELECT r.job_id,r.epoch,f.folder,j.status FROM render_cleanup r JOIN jobs j ON "
                "r.job_id=j.job_id AND j.epoch=r.epoch LEFT JOIN delivery_folders f ON "
                f"f.submission=COALESCE(j.batch_id,j.job_id) WHERE j.status IN {_TERMINAL}"
                + (" AND r.job_id=?" if job_id else ""), (job_id,) if job_id else (),
            ).fetchall()
        for row in renders:
            try:
                _remove_render_work(store, row["job_id"])
                with store._db() as db:
                    _clean_publication(store, db, row["job_id"], row["folder"],
                                       published=row["status"] == "succeeded")
                    db.execute("DELETE FROM render_cleanup WHERE job_id=? AND epoch=?",
                               (row["job_id"], row["epoch"]))
            except (OSError, ValueError) as error:
                _LOG.warning("Deferred render cleanup for %s: %s", row["job_id"], error)
        for row in pending:
            try:
                _remove_delivered_copy(store.root, row)
            except (OSError, ValueError) as error:
                _LOG.warning("Deferred subtitle cleanup for %s: %s", row["job_id"], error)
                continue
            with store._db() as db:
                db.execute(
                    "DELETE FROM subtitle_cleanup WHERE job_id=? AND epoch=?",
                    (row["job_id"], row["epoch"]),
                )
    except (sqlite3.OperationalError, OSError) as error:
        _LOG.warning("Deferred subtitle cleanup: %s", error)
