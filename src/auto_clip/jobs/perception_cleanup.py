"""Release temporary media when its submission finishes or pauses."""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import stat
from itertools import islice
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING
from uuid import uuid4

from auto_clip.jobs.subtitle_cleanup import reclaim_paused_publications

if TYPE_CHECKING:
    from auto_clip.jobs.store import JobStore

logger = logging.getLogger(__name__)
_TERMINAL = "('succeeded','processing_failed','rejected_input','no_suitable_clip')"


def _plain_directory(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise OSError(f"Expected a plain directory at {path}")


def _work_root(store: JobStore) -> Path:
    work = store.root / "work"
    _plain_directory(store.root)
    _plain_directory(work)
    if work.resolve(strict=True) != work:
        raise OSError(f"Unexpected work directory at {work}")
    return work


def _work_directory(store: JobStore, job_id: str, name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", job_id) or PureWindowsPath(job_id).is_reserved():
        raise OSError(f"Invalid work directory identifier {job_id!r}")
    owner = _work_root(store) / job_id
    target = owner / name
    _plain_directory(owner)
    _plain_directory(target)
    if target.resolve(strict=True) != target:
        raise OSError(f"Unexpected work directory at {target}")
    return target


def _rediscover_work(store: JobStore) -> None:
    # A timed-out worker may finish writing after its original marker was retired.
    # Inspect immediate job names in pages; never recursively scan historical renders.
    with os.scandir(_work_root(store)) as entries:
        while names := [entry.name for entry in islice(entries, 256)]:
            placeholders = ",".join("?" for _ in names)
            with store._db() as db:
                rows = db.execute(
                    f"SELECT job_id, COALESCE(batch_id,job_id) AS scope FROM jobs "
                    f"WHERE job_id IN ({placeholders}) AND status IN {_TERMINAL} "
                    "AND NOT EXISTS (SELECT 1 FROM perception_work w WHERE w.job_id=jobs.job_id)",
                    names,
                ).fetchall()
            found = []
            for row in rows:
                try:
                    _work_directory(store, row["job_id"], "perception")
                except FileNotFoundError:
                    continue
                except OSError as error:
                    logger.warning("Cannot inspect perception work for %s: %s", row["job_id"], error)
                else:
                    found.append((row["job_id"], row["scope"]))
            if found:
                with store._db() as db:
                    db.executemany(
                        "INSERT OR IGNORE INTO perception_work(job_id,scope) VALUES(?,?)", found,
                    )


def _idle_scope(db: sqlite3.Connection, scope: str) -> str | None:
    terminal, idle = db.execute(
        f"SELECT MIN(status IN {_TERMINAL}), "
        f"MIN(status IN {_TERMINAL} OR (batch_id IS NOT NULL AND status='paused')) "
        "FROM jobs WHERE COALESCE(batch_id,job_id)=?",
        (scope,),
    ).fetchone()
    return "terminal" if terminal else "paused" if idle else None


def _save_resume_analysis(db: sqlite3.Connection, scope: str) -> None:
    # Preserve paid branches even when a pause interrupts the sibling provider.
    db.execute("""
        INSERT OR REPLACE INTO checkpoints(job_id,stage,item_key,payload)
        SELECT (SELECT min(job_id) FROM jobs WHERE batch_id=? AND status='paused'),
               stage,item_key,payload FROM perception_cache
        WHERE scope=? AND stage IN ('output-asr','output-vision')
    """, (scope, scope))
    # Keep just the paid observations/dialogue of checkpointed, unfinished episodes.
    # A paused window may have exhausted its transport budget. Decoder timelines,
    # artifact paths and the batch-wide pool of reusable episodes can all go.
    db.execute("""
        UPDATE checkpoints AS c
        SET payload=json_set(c.payload,'$.resume_analysis',json_remove(p.payload,'$.media'))
        FROM perception_cache AS p JOIN jobs AS j ON p.scope=j.batch_id
        WHERE j.batch_id=? AND j.status='paused' AND j.job_id=c.job_id
          AND c.stage='perception' AND p.stage='output-perception'
          AND json_valid(c.payload) AND json_valid(p.payload)
          AND json_extract(c.payload,'$.cache_key')=p.item_key
    """, (scope,))


def _retire_directory(store: JobStore, job_id: str, name: str, retired: list[Path]) -> bool:
    # Only detach under the write transaction. Slow deletion happens after commit,
    # at a unique path that a resumed worker can never reuse.
    try:
        directory = _work_directory(store, job_id, name)
        target = directory.parent.parent / f".retired-cache-{uuid4().hex}"
        directory.rename(target)
    except FileNotFoundError:
        return True
    except OSError as error:
        logger.warning("Deferred %s cleanup for %s: %s", name, job_id, error)
        return False
    retired.append(target)
    return True


def _drop_work_render_entries(db: sqlite3.Connection, root: Path, jobs: set[str]) -> None:
    work = root / "work"
    stale = []
    for key, raw in db.execute("""
        SELECT item_key,json_extract(payload,'$.media.path') FROM cache
        WHERE stage IN ('render','output-render') AND json_valid(payload)
    """):
        if isinstance(raw, str) and Path(raw).is_relative_to(work):
            parts = Path(raw).relative_to(work).parts
            if len(parts) >= 3 and parts[0] in jobs and parts[1] == "renders":
                stale.append((key,))
    db.executemany("DELETE FROM cache WHERE item_key=?", stale)


def release_idle_scope(
    store: JobStore, db: sqlite3.Connection, scope: str,
) -> tuple[list[str], list[Path]]:
    """Release cache metadata and detach paused work inside the pause transaction."""
    state = _idle_scope(db, scope)
    if not state:
        return [], []
    if state == "paused":
        _save_resume_analysis(db, scope)
        reclaim_paused_publications(store, db, scope)
    owners = {row[0] for row in db.execute(
        "SELECT DISTINCT w.scope FROM perception_work w "
        "JOIN perception_pins p ON p.job_id=w.job_id WHERE p.scope=?", (scope,),
    )}
    db.execute("DELETE FROM episode_flights WHERE scope=?", (scope,))
    db.execute("DELETE FROM perception_cache WHERE scope=?", (scope,))
    db.execute("DELETE FROM perception_pins WHERE scope=?", (scope,))
    ready, retired = [], []
    for owner in owners | {scope}:
        owner_state = state if owner == scope else _idle_scope(db, owner)
        if not owner_state:
            continue
        if owner_state == "terminal":
            ready.extend(row[0] for row in db.execute(
                "SELECT w.job_id FROM perception_work w JOIN jobs j ON j.job_id=w.job_id "
                "WHERE w.scope=? AND COALESCE(j.batch_id,j.job_id)=w.scope "
                "AND NOT EXISTS (SELECT 1 FROM perception_pins p WHERE p.job_id=w.job_id)",
                (owner,),
            ))
            continue
        jobs = db.execute(
            "SELECT job_id,status,EXISTS(SELECT 1 FROM perception_pins p WHERE p.job_id=j.job_id) "
            "FROM jobs j WHERE batch_id=?", (owner,),
        ).fetchall()
        has_cache = db.execute(
            "SELECT 1 FROM perception_cache WHERE scope=? LIMIT 1", (owner,)
        ).fetchone()
        for job_id, status, pinned in jobs:
            if not pinned and not has_cache and _retire_directory(store, job_id, "perception", retired):
                db.execute("DELETE FROM perception_work WHERE job_id=?", (job_id,))
            if status != "succeeded" and owner == scope:
                _retire_directory(store, job_id, "renders", retired)
                _retire_directory(store, job_id, "subtitles", retired)
        if owner == scope:
            unfinished = {job_id for job_id, status, _ in jobs if status != "succeeded"}
            _drop_work_render_entries(db, store.root, unfinished)
    return ready, retired


def _remove_files(store: JobStore, job_ids: list[str]) -> None:
    removed = []
    for job_id in job_ids:
        try:
            target = _work_directory(store, job_id, "perception")
        except FileNotFoundError:
            pass
        except OSError as error:
            logger.warning("Cannot inspect perception work for %s: %s", job_id, error)
            continue
        else:
            try:
                shutil.rmtree(target)
            except OSError as error:
                # Another cleaner may already have removed this directory, or only
                # one of its children. Retain the marker while the directory exists.
                if not isinstance(error, FileNotFoundError) or os.path.lexists(target):
                    logger.warning("Cannot remove perception work for %s: %s", job_id, error)
                    continue
        removed.append((job_id,))
    if removed:
        with store._db() as db:
            db.executemany("DELETE FROM perception_work WHERE job_id=?", removed)


def remove_released_work(store: JobStore, ready: list[str], retired: list[Path]) -> None:
    _remove_files(store, ready)
    for path in retired:
        try:
            _plain_directory(path)
            if path.resolve(strict=True).parent != _work_root(store):
                raise OSError(f"Unexpected retired work directory at {path}")
            shutil.rmtree(path)
        except FileNotFoundError:
            pass
        except OSError as error:
            logger.warning("Deferred cleanup of %s: %s", path, error)


def reclaim_perception(store: JobStore, scope: str | None = None) -> None:
    """Best-effort sweep. Work rows survive deletion failures and process restarts."""
    try:
        retired = []
        if scope is None:
            try:
                _rediscover_work(store)
                retired.extend(p for p in _work_root(store).glob(".retired-cache-*")
                               if re.fullmatch(r"\.retired-cache-[0-9a-f]{32}", p.name))
            except OSError as error:
                logger.warning("Cannot scan perception work: %s", error)
            with store._db() as db:
                scopes = [row[0] for row in db.execute(
                    "SELECT scope FROM perception_work UNION SELECT scope FROM perception_cache "
                    "UNION SELECT scope FROM perception_pins "
                    "UNION SELECT batch_id FROM jobs WHERE status='paused' AND batch_id IS NOT NULL",
                )]
        else:
            scopes = [scope]
        for owner in scopes:
            with store._db() as db:
                db.execute("BEGIN IMMEDIATE")
                ready, detached = release_idle_scope(store, db, owner)
            remove_released_work(store, ready, detached)
        remove_released_work(store, [], retired)
    except sqlite3.OperationalError as error:
        logger.warning("Deferred perception cleanup: %s", error)
