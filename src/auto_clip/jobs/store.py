"""SQLite WAL job store with immutable uploads and lease-epoch fencing."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from collections.abc import Generator, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from io import BufferedIOBase
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Literal, TypeVar
from uuid import uuid4

from auto_clip.config import ConfigSnapshot, EditingStrategy, LongformOutputConfig
from auto_clip.jobs.budgets import BudgetExhausted
from auto_clip.jobs.exports import clip_filename, drama_title
from auto_clip.jobs.history import (
    CALL_ROLES,
    build_history_entry,
    read_attempts,
    read_stage_timings,
)
from auto_clip.jobs.input_cleanup import publish_upload, reclaim_inputs, upload_stage
from auto_clip.jobs.perception_cleanup import (
    reclaim_perception,
    release_idle_scope,
    remove_released_work,
)
from auto_clip.jobs.perception_migration import migrate_perception_cache
from auto_clip.jobs.subtitle_cleanup import file_identity, reclaim_subtitles, remove_owned_file
from auto_clip.models import (
    MAX_SERIES_EPISODES,
    BundleJobManifest,
    BundleQualityReport,
    BundleRenderedClip,
    InputAsset,
    InputBundle,
    InputEpisode,
    InputSeries,
    JobStatus,
    ManifestFile,
    ModelCallStatistic,
    ProcessingStatistics,
    StageStatistic,
    TechnicalReport,
)
from auto_clip.providers.base import CallEvent

Pipeline = Literal["legacy", "output-first-1", "enhanced-1"]
_LOG = logging.getLogger(__name__)
OUTPUT_FIRST_PIPELINE: Pipeline = "output-first-1"
ENHANCED_PIPELINE: Pipeline = "enhanced-1"
_EpisodeSources = TypeVar("_EpisodeSources", bound=InputSeries)

# Every window in a batch shares the same submission snapshot.
_BATCH_SELECT = (
    "SELECT batches.*, (SELECT json_extract(snapshot_json, '$.config.output.editing_strategy') "
    "FROM jobs WHERE jobs.batch_id=batches.batch_id LIMIT 1) AS editing_strategy, "
    "(SELECT pipeline FROM jobs WHERE jobs.batch_id=batches.batch_id LIMIT 1) AS pipeline "
    "FROM batches "
)

_SCOPED_PERCEPTION_STAGES = {
    "perception", "output-perception", "output-media", "output-asr", "output-vision",
    "enhanced-subtitles", "enhanced-boundaries", "enhanced-ocr",
}


class StaleLeaseError(RuntimeError):
    """A previous worker generation tried to mutate a job."""


class UploadSizeExceeded(ValueError):
    def __init__(self, index: int):
        self.index = index
        super().__init__("upload size exceeds bundle or episode limit")


class DuplicateEpisode(ValueError):
    def __init__(self, index: int, previous: int):
        self.index = index
        self.previous = previous
        super().__init__("episode source hashes must be unique")


@dataclass(frozen=True)
class UploadLimits:
    per_file_bytes: int = 500_000_000
    total_bytes: int = 2_000_000_000
    series_total_bytes: int = 50_000_000_000


@dataclass(frozen=True)
class EpisodeUpload:
    episode_id: str
    episode_index: int
    original_name: str
    stream: BinaryIO | BufferedIOBase | Generator[bytes, None, None]

    def chunks(self) -> Generator[bytes, None, None]:
        if isinstance(self.stream, Generator):
            yield from self.stream
        else:
            while chunk := self.stream.read(1024 * 1024):
                yield chunk


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    bundle: InputBundle
    snapshot: ConfigSnapshot
    status: JobStatus
    current_stage: str
    created_at: datetime
    deadline_at: datetime
    epoch: int
    manifest: dict | None
    reason: str | None
    pipeline: Pipeline
    batch_id: str | None = None

    @property
    def editing_strategy(self) -> EditingStrategy:
        output = self.snapshot.config.output
        return output.editing_strategy if isinstance(output, LongformOutputConfig) else "original"


@dataclass(frozen=True)
class JobLease:
    job_id: str
    worker_id: str
    epoch: int
    deadline_at: datetime


def _now(value: datetime | None) -> datetime:
    result = value or datetime.now(UTC)
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("time must include a timezone")
    return result.astimezone(UTC)


class JobStore:
    def __init__(
        self, root: Path, *, upload_limits: UploadLimits | None = None, reclaim_on_open: bool = True,
        require_base_render: bool = False,
    ):
        self.require_base_render = require_base_render
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "inputs").mkdir(exist_ok=True)
        (self.root / ".incoming").mkdir(exist_ok=True)
        (self.root / "work").mkdir(exist_ok=True)
        (self.root / "deliveries").mkdir(exist_ok=True)
        self.db_path = self.root / "jobs.sqlite3"
        self.finished_root = (self.root.parent if self.root.name == "data" else self.root) / "成片"
        self.upload_limits = upload_limits or UploadLimits()
        if min(
            self.upload_limits.per_file_bytes,
            self.upload_limits.total_bytes,
            self.upload_limits.series_total_bytes,
        ) <= 0:
            raise ValueError("upload limits must be positive")
        with self._db() as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY, bundle_json TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL, bundle_hash TEXT NOT NULL,
                    config_hash TEXT NOT NULL, status TEXT NOT NULL,
                    current_stage TEXT NOT NULL, created_at TEXT NOT NULL,
                    first_started_at TEXT, deadline_at TEXT NOT NULL, lease_owner TEXT,
                    lease_until TEXT, epoch INTEGER NOT NULL DEFAULT 0,
                    manifest_json TEXT, reason TEXT, pipeline TEXT NOT NULL DEFAULT 'legacy',
                    finished_at TEXT, batch_id TEXT, paused_at TEXT,
                    paused_processing_ms INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS jobs_identity ON jobs(bundle_hash, config_hash);
                CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created_at);
                CREATE TABLE IF NOT EXISTS subtitle_cleanup (
                    job_id TEXT PRIMARY KEY, epoch INTEGER NOT NULL, filename TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS retired_deliveries (
                    job_id TEXT PRIMARY KEY, subtitle BLOB
                );
                CREATE TABLE IF NOT EXISTS render_cleanup (
                    job_id TEXT PRIMARY KEY, epoch INTEGER NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS enqueue_finished_render AFTER UPDATE OF status ON jobs
                WHEN NEW.status IN ('succeeded','rejected_input','processing_failed','no_suitable_clip')
                BEGIN
                    INSERT OR REPLACE INTO render_cleanup VALUES(NEW.job_id,NEW.epoch);
                END;
                CREATE TABLE IF NOT EXISTS batches (
                    batch_id TEXT PRIMARY KEY, bundle_hash TEXT NOT NULL, config_hash TEXT NOT NULL,
                    first_episode INTEGER NOT NULL, last_episode INTEGER NOT NULL,
                    first_filename TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS batches_identity ON batches(bundle_hash, config_hash);
                CREATE INDEX IF NOT EXISTS batches_created ON batches(created_at);
                CREATE TABLE IF NOT EXISTS delivery_folders (
                    submission TEXT PRIMARY KEY, folder TEXT NOT NULL UNIQUE COLLATE NOCASE
                );
                CREATE TABLE IF NOT EXISTS checkpoints (
                    job_id TEXT NOT NULL, stage TEXT NOT NULL, item_key TEXT NOT NULL,
                    payload TEXT NOT NULL, PRIMARY KEY(job_id,stage,item_key)
                );
                CREATE TABLE IF NOT EXISTS budget (
                    job_id TEXT NOT NULL, kind TEXT NOT NULL, item_key TEXT NOT NULL,
                    PRIMARY KEY(job_id,kind,item_key)
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    job_id TEXT NOT NULL, logical_call_id TEXT NOT NULL,
                    count INTEGER NOT NULL, PRIMARY KEY(job_id,logical_call_id)
                );
                CREATE TABLE IF NOT EXISTS call_events (
                    job_id TEXT NOT NULL, logical_call_id TEXT NOT NULL,
                    attempt_no INTEGER NOT NULL, event_type TEXT NOT NULL,
                    phase TEXT, at TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS call_events_job ON call_events(job_id);
                CREATE TABLE IF NOT EXISTS cache (
                    item_key TEXT PRIMARY KEY, stage TEXT NOT NULL,
                    schema_version TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS encoding (
                    job_id TEXT PRIMARY KEY, epoch INTEGER NOT NULL, lease_until TEXT NOT NULL
                );
                """
            )
            db.execute("BEGIN IMMEDIATE")
            if "sha256" not in {r["name"] for r in db.execute("PRAGMA table_info(subtitle_cleanup)")}:
                db.execute("ALTER TABLE subtitle_cleanup ADD COLUMN sha256 TEXT")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
            if "pipeline" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN pipeline TEXT NOT NULL DEFAULT 'legacy'")
            if "finished_at" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN finished_at TEXT")
            if "batch_id" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN batch_id TEXT")
            if "paused_at" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN paused_at TEXT")
            if "paused_processing_ms" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN paused_processing_ms INTEGER NOT NULL DEFAULT 0")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_batch ON jobs(batch_id)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS episode_flights(scope TEXT, item_key TEXT, "
                "job_id TEXT NOT NULL, epoch INTEGER NOT NULL, PRIMARY KEY(scope,item_key))"
            )
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='perception_cache'"
            ).fetchone():
                db.execute(
                    "CREATE TABLE perception_cache(scope TEXT NOT NULL, stage TEXT NOT NULL, "
                    "item_key TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(scope,stage,item_key))"
                )
                db.execute("CREATE TABLE perception_work(job_id TEXT PRIMARY KEY,scope TEXT NOT NULL)")
                db.execute("CREATE INDEX perception_work_scope ON perception_work(scope)")
                db.execute(
                    "CREATE TABLE perception_pins(scope TEXT NOT NULL,job_id TEXT NOT NULL, "
                    "PRIMARY KEY(scope,job_id))"
                )
                db.execute("CREATE INDEX perception_pins_job ON perception_pins(job_id)")
                db.execute("CREATE INDEX IF NOT EXISTS jobs_scope_status ON jobs(COALESCE(batch_id,job_id),status)")
                migrate_perception_cache(db, self.root)
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='input_content'"
            ).fetchone():
                from auto_clip.jobs.input_storage import is_managed_input

                db.execute("CREATE TABLE input_content(sha256 TEXT PRIMARY KEY, relative_path TEXT NOT NULL)")
                # Seed only hints. A source must pass a fresh content check before linking.
                historical = db.execute("""
                    SELECT DISTINCT json_extract(e.value,'$.asset.sha256') AS digest,
                                    json_extract(e.value,'$.asset.path') AS path
                    FROM jobs JOIN json_each(
                        CASE WHEN json_valid(bundle_json) THEN bundle_json END,'$.episodes'
                    ) e WHERE e.type='object'
                    ORDER BY path
                """)
                inputs = self.root / "inputs"
                for row in historical:
                    if not isinstance(row["path"], str) or not isinstance(row["digest"], str):
                        continue
                    path = Path(row["path"])
                    if is_managed_input(inputs, path):
                        db.execute(
                            "INSERT OR IGNORE INTO input_content VALUES(?,?)",
                            (row["digest"], path.relative_to(inputs).as_posix()),
                        )
        if reclaim_on_open:
            reclaim_inputs(self)
            reclaim_perception(self)
            reclaim_subtitles(self)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _row(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=row["job_id"],
            bundle=InputBundle.model_validate_json(row["bundle_json"]),
            snapshot=ConfigSnapshot.model_validate_json(row["snapshot_json"]),
            status=row["status"],
            current_stage=row["current_stage"],
            created_at=datetime.fromisoformat(row["created_at"]),
            deadline_at=datetime.fromisoformat(row["deadline_at"]),
            epoch=row["epoch"],
            manifest=json.loads(row["manifest_json"]) if row["manifest_json"] else None,
            reason=row["reason"],
            pipeline=row["pipeline"],
            batch_id=row["batch_id"],
        )

    @contextmanager
    def _persist_uploads(
        self,
        uploads: tuple[EpisodeUpload, ...],
        *,
        model: type[_EpisodeSources],
        total_limit: int,
    ) -> Iterator[tuple[sqlite3.Connection, _EpisodeSources]]:
        total = 0
        with upload_stage(self) as stage:
            details = []
            staged_stats = {}
            seen_hashes = {}
            for upload in uploads:
                original = upload.original_name.replace("\\", "/").split("/")[-1]
                suffix = Path(original).suffix.lower()
                if suffix not in {".mp4", ".mov"}:
                    raise ValueError("input must be MP4 or MOV")
                name = f"{upload.episode_index:04d}{suffix}"
                path = stage / name
                digest = hashlib.sha256()
                size = 0
                with path.open("wb") as target, closing(upload.chunks()) as chunks:
                    for chunk in chunks:
                        size += len(chunk)
                        total += len(chunk)
                        if (
                            size > self.upload_limits.per_file_bytes
                            or total > total_limit
                        ):
                            raise UploadSizeExceeded(upload.episode_index)
                        target.write(chunk)
                        digest.update(chunk)
                if size == 0:
                    raise ValueError("input size must be positive")
                checksum = digest.hexdigest()
                if checksum in seen_hashes:
                    raise DuplicateEpisode(upload.episode_index, seen_hashes[checksum])
                seen_hashes[checksum] = upload.episode_index
                staged_stats[name] = path.stat()
                details.append((upload, original, name, checksum, size))
            provisional = model(
                episodes=tuple(
                    InputEpisode(
                        episode_id=upload.episode_id,
                        episode_index=upload.episode_index,
                        asset=InputAsset(
                            asset_id=f"episode-{upload.episode_index}",
                            sha256=digest,
                            path=stage / name,
                            original_name=original,
                            size_bytes=size,
                        ),
                    )
                    for upload, original, name, digest, size in details
                )
            )
            with publish_upload(self, provisional, staged_stats) as submission:
                yield submission

    @staticmethod
    def _insert_job(
        db: sqlite3.Connection,
        bundle: InputBundle,
        snapshot: ConfigSnapshot,
        created: datetime,
        pipeline: Pipeline,
        *,
        batch_id: str | None = None,
    ) -> str:
        job_id = uuid4().hex
        db.execute(
            "INSERT INTO jobs(job_id,bundle_json,snapshot_json,bundle_hash,config_hash,"
            "status,current_stage,created_at,deadline_at,pipeline,batch_id) "
            "VALUES(?,?,?,?,?,'queued','queued',?,?,?,?)",
            (
                job_id, bundle.model_dump_json(), snapshot.model_dump_json(),
                bundle.bundle_hash, snapshot.sha256, created.isoformat(),
                (created + timedelta(seconds=snapshot.config.execution.job_timeout_s)).isoformat(),
                pipeline, batch_id,
            ),
        )
        db.execute(
            "INSERT INTO perception_work(job_id,scope) VALUES(?,?)", (job_id, batch_id or job_id)
        )
        return job_id

    def submit_uploads(
        self,
        uploads: tuple[EpisodeUpload, ...],
        snapshot: ConfigSnapshot,
        *,
        now: datetime | None = None,
        force: bool = False,
        pipeline: Pipeline = OUTPUT_FIRST_PIPELINE,
    ) -> str:
        if snapshot.config.config_version != 2:
            raise ValueError("bundle jobs require a v2 configuration snapshot")
        if not 2 <= len(uploads) <= 6:
            raise ValueError("bundle requires two to six episodes")
        created = _now(now)
        with self._persist_uploads(
            uploads, model=InputBundle, total_limit=self.upload_limits.total_bytes,
        ) as (db, bundle):
            if not force:
                row = db.execute(
                    "SELECT job_id FROM jobs WHERE bundle_hash=? AND config_hash=? AND pipeline=? "
                    "AND batch_id IS NULL AND status IN ('succeeded', 'running', 'queued') "
                    "AND json_extract(manifest_json, '$.delivery_mode') IS NOT 'local_fallback' "
                    "ORDER BY CASE status WHEN 'succeeded' THEN 0 WHEN 'running' THEN 1 ELSE 2 END, "
                    "created_at ASC, rowid ASC LIMIT 1",
                    (bundle.bundle_hash, snapshot.sha256, pipeline),
                ).fetchone()
                if row:
                    return row["job_id"]
            return self._insert_job(db, bundle, snapshot, created, pipeline)

    def submit_series(
        self,
        uploads: tuple[EpisodeUpload, ...],
        snapshot: ConfigSnapshot,
        *,
        force: bool = False,
        match_filename: bool = False,
        pipeline: Pipeline = OUTPUT_FIRST_PIPELINE,
    ) -> str:
        if snapshot.config.config_version != 2:
            raise ValueError("series batches require a v2 configuration snapshot")
        if not 2 <= len(uploads) <= MAX_SERIES_EPISODES:
            raise ValueError("invalid series episode count")
        with self._persist_uploads(
            uploads, model=InputSeries, total_limit=self.upload_limits.series_total_bytes,
        ) as (db, series):
            created = _now(None)
            episodes = series.episodes
            if not force:
                # An explicit spreadsheet title also determines the delivery folder.
                filename = episodes[0].asset.original_name if match_filename else None
                row = db.execute(
                    "SELECT batch_id FROM batches WHERE bundle_hash=? AND config_hash=? "
                    "AND (? IS NULL OR first_filename=?) "
                    "AND NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.batch_id=batches.batch_id "
                    "AND (jobs.pipeline<>? OR jobs.config_hash<>batches.config_hash)) "
                    "AND (EXISTS (SELECT 1 FROM jobs WHERE jobs.batch_id=batches.batch_id "
                    "AND status='paused') OR NOT EXISTS (SELECT 1 FROM jobs "
                    "WHERE jobs.batch_id=batches.batch_id "
                    "AND json_extract(manifest_json, '$.delivery_mode')='local_fallback')) "
                    "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    (series.bundle_hash, snapshot.sha256, filename, filename, pipeline),
                ).fetchone()
                if row is not None:
                    return row["batch_id"]
            batch_id = uuid4().hex
            db.execute(
                "INSERT INTO batches(batch_id,bundle_hash,config_hash,first_episode,last_episode,"
                "first_filename,created_at) VALUES(?,?,?,?,?,?,?)",
                (
                    batch_id, series.bundle_hash, snapshot.sha256, episodes[0].episode_index,
                    episodes[-1].episode_index, episodes[0].asset.original_name, created.isoformat(),
                ),
            )
            for width in (2, 3, 4):
                for start in range(len(episodes) - width + 1):
                    bundle = InputBundle(episodes=episodes[start : start + width])
                    self._insert_job(
                        db, bundle, snapshot, created, pipeline, batch_id=batch_id,
                    )
            return batch_id

    @staticmethod
    def _batch_summary(row: sqlite3.Row, counts: dict[str, int]) -> dict:
        queued, running, succeeded, failed = (
            counts.get(status, 0) for status in ("queued", "running", "succeeded", "failed")
        )
        paused = counts.get("paused", 0)
        if paused:
            status = "paused"
        elif running or (queued and (succeeded or failed)):
            status = "running"
        elif queued:
            status = "queued"
        elif failed:
            status = "partial" if succeeded else "failed"
        else:
            status = "succeeded"
        summary_counts = {"queued": queued, "running": running, "succeeded": succeeded, "failed": failed}
        if paused:
            summary_counts["paused"] = paused
        return {
            "batch_id": row["batch_id"],
            "pipeline": row["pipeline"],
            "editing_strategy": "enhanced" if row["editing_strategy"] == "enhanced" else "original",
            "status": status,
            "first_episode": row["first_episode"],
            "last_episode": row["last_episode"],
            "first_filename": row["first_filename"],
            "created_at": row["created_at"],
            "total": sum(summary_counts.values()),
            "counts": summary_counts,
        }

    @staticmethod
    def _batch_counts(db: sqlite3.Connection, batch_id: str) -> dict[str, int]:
        rows = db.execute(
            "SELECT CASE WHEN status IN ('queued','running','paused','succeeded') THEN status "
            "ELSE 'failed' END AS category, COUNT(*) AS count "
            "FROM jobs WHERE batch_id=? GROUP BY category",
            (batch_id,),
        )
        return {row["category"]: row["count"] for row in rows}

    @staticmethod
    def _require_batch(db: sqlite3.Connection, batch_id: str) -> None:
        if not db.execute("SELECT 1 FROM batches WHERE batch_id=?", (batch_id,)).fetchone():
            raise KeyError(batch_id)

    def pause_batch(self, batch_id: str, *, now: datetime | None = None) -> int:
        """Fence current workers and persist the pause for each unfinished window."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_batch(db, batch_id)
            updated = db.execute(
                "UPDATE jobs SET status='paused', paused_at=?, epoch=epoch+1, "
                "lease_owner=NULL, lease_until=NULL "
                "WHERE batch_id=? AND status IN ('queued','running')",
                (_now(now).isoformat(), batch_id),
            )
            # Fencing the lease cannot stop a native encoder synchronously. Its
            # worker releases the slot after exit; crashed owners age out.
            count = updated.rowcount
            ready, retired = release_idle_scope(self, db, batch_id)
        remove_released_work(self, ready, retired)
        return count

    def resume_batch(self, batch_id: str, *, now: datetime | None = None) -> int:
        """Return paused windows to the queue with their remaining processing time."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_batch(db, batch_id)
            current = _now(now)
            rows = db.execute(
                "SELECT job_id,deadline_at,first_started_at,paused_at FROM jobs "
                "WHERE batch_id=? AND status='paused'", (batch_id,),
            ).fetchall()
            if rows:
                branches = (
                    " FROM checkpoints WHERE stage IN ('output-asr','output-vision') "
                    "AND job_id IN (SELECT job_id FROM jobs WHERE batch_id=? AND status='paused')"
                )
                db.execute(
                    "INSERT OR REPLACE INTO perception_cache(scope,stage,item_key,payload) "
                    "SELECT ?,stage,item_key,payload" + branches, (batch_id, batch_id),
                )
                db.execute("DELETE" + branches, (batch_id,))
            for row in rows:
                deadline = datetime.fromisoformat(row["deadline_at"])
                paused_ms = 0
                if row["first_started_at"] is not None:
                    pause = max(timedelta(), current - datetime.fromisoformat(row["paused_at"]))
                    deadline += pause
                    paused_ms = pause // timedelta(milliseconds=1)
                db.execute(
                    "UPDATE jobs SET status='queued',paused_at=NULL,deadline_at=?, "
                    "paused_processing_ms=paused_processing_ms+? WHERE job_id=?",
                    (deadline.isoformat(), paused_ms, row["job_id"]),
                )
            return len(rows)

    def _video_url(self, job_id: str, recorded_path: str | None) -> str | None:
        if recorded_path:
            path = Path(recorded_path)
            if path.parent.parent == self.finished_root and path.resolve() == path and path.is_file():
                return f"/jobs/{job_id}/artifacts/clip.mp4"
        return None

    def available_artifacts(self, job: JobRecord) -> list[str]:
        if job.status != "succeeded" or not job.manifest:
            return []
        with self._db() as db:
            retired = db.execute(
                "SELECT subtitle IS NOT NULL FROM retired_deliveries WHERE job_id=?", (job.job_id,),
            ).fetchone()
        if retired:
            return (["clip.srt"] if retired[0] else []) + ["manifest.json"]
        names = []
        for name in (item["name"] for item in job.manifest["files"]):
            try:
                if self.expected_artifact_path(job, name).is_file():
                    names.append(name)
            except FileNotFoundError:
                continue
        return [*names, "manifest.json"]

    def stored_attachment(self, job_id: str, name: str) -> bytes | None:
        if name not in {"manifest.json", "clip.srt"}:
            return None
        with self._db() as db:
            row = db.execute(
                "SELECT manifest_json, subtitle FROM jobs LEFT JOIN retired_deliveries USING(job_id) "
                "WHERE job_id=? AND status='succeeded' AND manifest_json IS NOT NULL", (job_id,),
            ).fetchone()
        if row is None:
            return None
        if name == "manifest.json":
            return row["manifest_json"].encode("utf-8")
        content = row["subtitle"]
        if content is not None and any(
            item["name"] == name and hashlib.sha256(content).hexdigest() == item["sha256"]
            for item in json.loads(row["manifest_json"])["files"]
        ):
            return content
        return None

    @staticmethod
    def _enhancement(db, job_id, pipeline, status):
        if pipeline != ENHANCED_PIPELINE or status != "succeeded":
            return {}
        # Only report the published artefact. Selection can differ after a failed encode.
        row = db.execute(
            "SELECT json_extract(c.payload, '$.value.summary') AS result "
            "FROM checkpoints c JOIN jobs j ON j.job_id=c.job_id "
            "WHERE c.job_id=? AND c.stage='enhanced' AND c.item_key='delivery' "
            "AND json_extract(c.payload, '$.value.sha256')=json_extract(j.manifest_json,'$.clip_hash')",
            (job_id,),
        ).fetchone()
        if row is None or not row["result"]:
            return {}
        summary = json.loads(row["result"])
        fields = (
            "outcome", "reason", "mode", "fallback_reason", "changed_segments", "scene_count",
            "candidate_count", "repair_count", "issue_count", "subtitle_sources", "candidate_id",
            "event_review", "event_count", "excluded_visual_count", "blocked_count",
            "confirmed_dialogue_count", "input_episode_count", "base_episode_count",
            "delivered_episode_count", "delivered_segment_count",
        )
        info = {k: summary[k] for k in fields if k in summary}
        if info.get("outcome") == "enhanced" and isinstance(summary.get("story"), dict):
            info["story"] = {k: summary["story"][k]
                             for k in ("complete_chains", "chain_count", "supported_ending",
                                       "adjusted_joins", "restored_lines", "semantic_bridges",
                                       "state_bridges", "climax_joins", "completed_scenes",
                                       "identity_tracks", "peak_groups", "multimodal_peaks", "explained_reactions",
                                       "motion_windows", "motion_releases", "voice_joins")
                             if k in summary["story"]}
        return {"enhancement": info}

    def enhancement_result(self, job: JobRecord) -> dict:
        if job.pipeline != ENHANCED_PIPELINE:
            return {}
        with self._db() as db:
            return self._enhancement(db, job.job_id, job.pipeline, job.status)

    def batch_details(self, batch_id: str) -> dict:
        with self._db() as db:
            db.execute("BEGIN")
            row = db.execute(_BATCH_SELECT + "WHERE batch_id=?", (batch_id,)).fetchone()
            if row is None:
                raise KeyError(batch_id)
            summary = self._batch_summary(row, self._batch_counts(db, batch_id))
            jobs = db.execute(
                "SELECT job_id, pipeline, status, current_stage, reason, "
                "json_extract(bundle_json, '$.episodes[0].episode_index') AS first_episode, "
                "json_extract(bundle_json, '$.episodes[#-1].episode_index') AS last_episode, "
                "json_extract(manifest_json, '$.actual_duration_ms') AS actual_duration_ms, "
                "json_extract(manifest_json, '$.delivery_mode') AS delivery_mode, "
                "CASE WHEN NOT EXISTS (SELECT 1 FROM retired_deliveries r WHERE r.job_id=jobs.job_id) "
                "THEN json_extract(manifest_json, '$.files[0].path') END AS video_path "
                "FROM jobs WHERE batch_id=? ORDER BY rowid",
                (batch_id,),
            )
            summary["jobs"] = []
            for job in jobs:
                item = dict(job)
                item["editing_strategy"] = summary["editing_strategy"]
                item.update(self._enhancement(db, job["job_id"], job["pipeline"], job["status"]))
                path = item.pop("video_path")
                item["download_url"] = self._video_url(item["job_id"], path)
                summary["jobs"].append(item)
            return summary

    def batch_history(self, *, limit: int, offset: int) -> dict:
        with self._db() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT COUNT(*) FROM batches").fetchone()[0]
            rows = db.execute(
                _BATCH_SELECT + "ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            batches = [
                self._batch_summary(row, self._batch_counts(db, row["batch_id"])) for row in rows
            ]
            return {"batches": batches, "total": total, "limit": limit, "offset": offset}

    def get(self, job_id: str) -> JobRecord:
        with self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self._row(row)

    def list_jobs(self) -> tuple[JobRecord, ...]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at, rowid").fetchall()
        return tuple(map(self._row, rows))

    def pending_job_ids(self) -> tuple[str, ...]:
        with self._db() as db:
            rows = db.execute(
                "SELECT job_id FROM jobs WHERE status IN ('queued','running') "
                "ORDER BY created_at, rowid",
            )
            return tuple(row["job_id"] for row in rows)

    def history(self, *, limit: int, offset: int, now: datetime | None = None) -> dict:
        with self._db() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            rows = db.execute(
                "SELECT jobs.*, EXISTS(SELECT 1 FROM retired_deliveries r WHERE r.job_id=jobs.job_id) "
                "AS retired FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            current = _now(now)
            entries = []
            for row in rows:
                job = self._row(row)
                files = (job.manifest or {}).get("files", [])
                video = next((f["path"] for f in files if f["name"] == "clip.mp4"), None)
                entries.append(build_history_entry(
                    job, row, read_attempts(db, job.job_id), read_stage_timings(db, job.job_id),
                    current, None if row["retired"] else self._video_url(job.job_id, video),
                ))
                entries[-1].update(self._enhancement(db, job.job_id, job.pipeline, job.status))
        return {"jobs": entries, "total": total, "limit": limit, "offset": offset}

    @staticmethod
    def _assert_lease(
        db: sqlite3.Connection,
        lease: JobLease,
        now: datetime,
        *,
        allow_deadline_expired: bool = False,
    ) -> str:
        row = db.execute(
            "SELECT status,epoch,lease_owner,lease_until,deadline_at,COALESCE(batch_id,job_id) AS scope "
            "FROM jobs WHERE job_id=?",
            (lease.job_id,),
        ).fetchone()
        if (
            row is None
            or row["status"] != "running"
            or row["epoch"] != lease.epoch
            or row["lease_owner"] != lease.worker_id
            or row["lease_until"] is None
            or datetime.fromisoformat(row["lease_until"]) <= now
            or (not allow_deadline_expired and datetime.fromisoformat(row["deadline_at"]) <= now)
        ):
            raise StaleLeaseError("job lease is stale or expired")
        return row["scope"]

    @contextmanager
    def _claim_transaction(self, current: datetime) -> Iterator[sqlite3.Connection]:
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            expired = db.execute(
                "UPDATE jobs SET status='processing_failed', current_stage='finished', "
                "reason='Job deadline exceeded', finished_at=?, lease_owner=NULL, lease_until=NULL "
                "WHERE status IN ('queued','running') AND deadline_at<=? "
                "AND (batch_id IS NULL OR first_started_at IS NOT NULL)",
                (current.isoformat(), current.isoformat()),
            ).rowcount
            yield db
        if expired:
            reclaim_subtitles(self)
            reclaim_perception(self)
            reclaim_inputs(self)

    def claim(
        self,
        worker_id: str,
        *,
        now: datetime | None = None,
        lease_seconds: int = 60,
        max_active: int | None = None,
        job_id: str | None = None,
    ) -> JobLease | None:
        current = _now(now)
        if not worker_id or lease_seconds <= 0 or (max_active is not None and max_active <= 0):
            raise ValueError("worker and lease limits must be positive")
        with self._claim_transaction(current) as db:
            active = db.execute(
                "SELECT COUNT(*) AS count, MIN(COALESCE(json_extract(snapshot_json, "
                "'$.config.execution.max_active_jobs'), 1)) AS active_limit "
                "FROM jobs WHERE status='running' AND lease_until>?",
                (current.isoformat(),),
            ).fetchone()
            count = active["count"]
            if (active["active_limit"] is not None and count >= active["active_limit"]) or (
                max_active is not None and count >= max_active
            ):
                return None
            query = (
                "SELECT job_id,epoch,deadline_at,batch_id,first_started_at, "
                "json_extract(snapshot_json, '$.config.execution.job_timeout_s') AS timeout_s "
                "FROM jobs WHERE "
                "(status='queued' OR (status='running' AND lease_until<=?)) "
                "AND (deadline_at>? OR (batch_id IS NOT NULL AND first_started_at IS NULL)) "
                "AND COALESCE(json_extract(snapshot_json, '$.config.execution.max_active_jobs'), 1)>?"
            )
            args: list[str | int] = [current.isoformat(), current.isoformat(), count]
            if job_id:
                query += " AND job_id=?"
                args.append(job_id)
            query += " ORDER BY created_at, rowid LIMIT 1"
            row = db.execute(query, args).fetchone()
            if row is None:
                return None
            epoch = row["epoch"] + 1
            # A batch may spend longer in the queue than an individual window's processing limit.
            deadline = (
                current + timedelta(seconds=row["timeout_s"])
                if row["batch_id"] and row["first_started_at"] is None
                else datetime.fromisoformat(row["deadline_at"])
            )
            db.execute(
                "UPDATE jobs SET status='running', epoch=?, lease_owner=?, lease_until=?, deadline_at=?, "
                "first_started_at=COALESCE(first_started_at,?), "
                "current_stage=CASE WHEN current_stage='queued' THEN 'starting' ELSE current_stage END "
                "WHERE job_id=?",
                (
                    epoch,
                    worker_id,
                    (current + timedelta(seconds=lease_seconds)).isoformat(),
                    deadline.isoformat(),
                    current.isoformat(),
                    row["job_id"],
                ),
            )
            db.execute(
                "INSERT OR IGNORE INTO perception_work(job_id,scope) VALUES(?,?)",
                (row["job_id"], row["batch_id"] or row["job_id"]),
            )
            return JobLease(row["job_id"], worker_id, epoch, deadline)

    def heartbeat(
        self, lease: JobLease, *, now: datetime | None = None, lease_seconds: int = 60
    ) -> None:
        current = _now(now)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._assert_lease(db, lease, current)
            until = (current + timedelta(seconds=lease_seconds)).isoformat()
            db.execute("UPDATE jobs SET lease_until=? WHERE job_id=?", (until, lease.job_id))
            db.execute(
                "UPDATE encoding SET lease_until=? WHERE job_id=? AND epoch=?",
                (until, lease.job_id, lease.epoch),
            )

    def checkpoint(
        self,
        lease: JobLease,
        stage: str,
        key: str,
        payload: dict,
        *,
        now: datetime | None = None,
    ) -> None:
        current = _now(now)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._assert_lease(db, lease, current)
            self._write_checkpoint(db, lease.job_id, stage, key, payload)
            db.execute("UPDATE jobs SET current_stage=? WHERE job_id=?", (stage, lease.job_id))

    def get_checkpoint(self, job_id: str, stage: str, key: str) -> dict | None:
        with self._db() as db:
            row = db.execute(
                "SELECT payload FROM checkpoints WHERE job_id=? AND stage=? AND item_key=?",
                (job_id, stage, key),
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def record_stage_timing(
        self, lease: JobLease, stage: str, key: str, payload: dict, *, update_progress: bool = False
    ) -> None:
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._assert_lease(db, lease, _now(None), allow_deadline_expired=True)
            self._write_checkpoint(db, lease.job_id, stage, key, payload)
            if update_progress:
                db.execute("UPDATE jobs SET current_stage=? WHERE job_id=?", (stage, lease.job_id))

    @staticmethod
    def _write_checkpoint(db, job_id, stage, key, payload) -> None:
        db.execute(
            "INSERT OR REPLACE INTO checkpoints(job_id,stage,item_key,payload) VALUES(?,?,?,?)",
            (job_id, stage, key, json.dumps(payload, separators=(",", ":"))),
        )

    def finish_failure(
        self,
        lease: JobLease,
        status: Literal["no_suitable_clip", "processing_failed", "rejected_input"],
        reason: str,
        *,
        now: datetime | None = None,
    ) -> None:
        current = _now(now)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            scope = self._assert_lease(db, lease, current, allow_deadline_expired=True)
            db.execute(
                "UPDATE jobs SET status=?,current_stage='finished',reason=?,"
                "finished_at=?,lease_owner=NULL,lease_until=NULL WHERE job_id=?",
                (status, reason[:500], current.isoformat(), lease.job_id),
            )
            db.execute(
                "DELETE FROM encoding WHERE job_id=? AND epoch=?", (lease.job_id, lease.epoch)
            )
        reclaim_subtitles(self, lease.job_id)
        reclaim_perception(self, scope)
        reclaim_inputs(self, scope)

    def reserve_budget(
        self,
        lease: JobLease,
        kind: str,
        key: str,
        limit: int,
        *,
        now: datetime | None = None,
    ) -> int:
        current = _now(now)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._assert_lease(db, lease, current)
            count = db.execute(
                "SELECT COUNT(*) AS count FROM budget WHERE job_id=? AND kind=?",
                (lease.job_id, kind),
            ).fetchone()["count"]
            exists = db.execute(
                "SELECT 1 FROM budget WHERE job_id=? AND kind=? AND item_key=?",
                (lease.job_id, kind, key),
            ).fetchone()
            if exists:
                return count
            if count >= limit:
                raise BudgetExhausted(f"{kind} budget exhausted")
            db.execute(
                "INSERT INTO budget(job_id,kind,item_key) VALUES(?,?,?)",
                (lease.job_id, kind, key),
            )
            return count + 1

    def budget_used(self, job_id: str, kind: str) -> int:
        with self._db() as db:
            return db.execute(
                "SELECT COUNT(*) AS count FROM budget WHERE job_id=? AND kind=?",
                (job_id, kind),
            ).fetchone()["count"]

    def start_recovery(
        self, lease: JobLease, action: dict, limit: int, *, now: datetime | None = None
    ) -> None:
        """Commit the one recovery allowance and route in the same transaction."""
        current = _now(now)
        payload = {"action": action, "elapsed_ms": 0, "cache_hit": False}
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._assert_lease(db, lease, current)
            old = db.execute(
                "SELECT payload FROM checkpoints WHERE job_id=? AND stage='recovery' "
                "AND item_key='round:1'",
                (lease.job_id,),
            ).fetchone()
            if old is not None:
                if json.loads(old["payload"])["action"] != action:
                    raise ValueError("recovery route changed after checkpoint")
                return
            count = db.execute(
                "SELECT COUNT(*) AS count FROM budget WHERE job_id=? AND kind='recovery'",
                (lease.job_id,),
            ).fetchone()["count"]
            if count >= limit:
                raise BudgetExhausted("recovery budget exhausted")
            db.execute(
                "INSERT INTO budget(job_id,kind,item_key) VALUES(?,'recovery','recovery:1')",
                (lease.job_id,),
            )
            db.execute(
                "INSERT INTO checkpoints(job_id,stage,item_key,payload) VALUES(?, 'recovery', 'round:1', ?)",
                (lease.job_id, json.dumps(payload, separators=(",", ":"))),
            )
            db.execute("UPDATE jobs SET current_stage='recovery' WHERE job_id=?", (lease.job_id,))

    def next_transport_attempt(
        self,
        lease: JobLease,
        logical_call_id: str,
        *,
        now: datetime | None = None,
        max_attempts: int = 2,
    ) -> int:
        current = _now(now)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._assert_lease(db, lease, current)
            reserved = db.execute(
                "SELECT 1 FROM budget WHERE job_id=? AND item_key=?",
                (lease.job_id, logical_call_id),
            ).fetchone()
            if not reserved:
                raise ValueError("logical provider call has no budget reservation")
            row = db.execute(
                "SELECT count FROM attempts WHERE job_id=? AND logical_call_id=?",
                (lease.job_id, logical_call_id),
            ).fetchone()
            count = row["count"] if row else 0
            if count >= max_attempts:
                raise BudgetExhausted("transport attempt budget exhausted")
            db.execute(
                "INSERT INTO attempts(job_id,logical_call_id,count) VALUES(?,?,?) "
                "ON CONFLICT(job_id,logical_call_id) DO UPDATE SET count=excluded.count",
                (lease.job_id, logical_call_id, count + 1),
            )
            return count + 1

    def record_call_event(self, lease: JobLease, event: CallEvent) -> None:
        current = _now(None)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._assert_lease(db, lease, current, allow_deadline_expired=True)
            db.execute(
                "INSERT INTO call_events(job_id,logical_call_id,attempt_no,event_type,phase,at,payload) "
                "VALUES(?,?,?,?,?,?,?)",
                (
                    lease.job_id,
                    event.logical_call_id,
                    event.attempt_no,
                    event.event_type,
                    event.phase,
                    event.at.isoformat(),
                    event.model_dump_json(),
                ),
            )

    def acquire_encode_slot(
        self,
        lease: JobLease,
        maximum: int,
        *,
        now: datetime | None = None,
    ) -> bool:
        current = _now(now)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._assert_lease(db, lease, current)
            db.execute("DELETE FROM encoding WHERE lease_until<=?", (current.isoformat(),))
            holder = db.execute("SELECT epoch FROM encoding WHERE job_id=?", (lease.job_id,)).fetchone()
            if holder is not None:
                return holder["epoch"] == lease.epoch
            occupied = db.execute(
                "SELECT COUNT(*) AS count, MIN(COALESCE(json_extract(jobs.snapshot_json, "
                "'$.config.execution.max_encode_jobs'), 1)) AS active_limit "
                "FROM encoding JOIN jobs USING(job_id)"
            ).fetchone()
            if occupied["active_limit"] is not None:
                maximum = min(maximum, occupied["active_limit"])
            if occupied["count"] >= maximum:
                return False
            until = db.execute(
                "SELECT lease_until FROM jobs WHERE job_id=?", (lease.job_id,)
            ).fetchone()["lease_until"]
            db.execute(
                "INSERT INTO encoding(job_id,epoch,lease_until) VALUES(?,?,?)",
                (lease.job_id, lease.epoch, until),
            )
            return True

    def release_encode_slot(self, lease: JobLease) -> None:
        with self._db() as db:
            db.execute(
                "DELETE FROM encoding WHERE job_id=? AND epoch=?", (lease.job_id, lease.epoch)
            )

    def claim_episode(self, lease: JobLease, key: str) -> bool:
        current = _now(None)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            scope = self._assert_lease(db, lease, current)
            db.execute(
                "DELETE FROM episode_flights WHERE scope=? AND item_key=? AND NOT EXISTS "
                "(SELECT 1 FROM jobs j WHERE j.job_id=episode_flights.job_id "
                "AND j.epoch=episode_flights.epoch AND j.status='running' AND j.lease_until>? "
                "AND j.deadline_at>?)", (scope, key, current.isoformat(), current.isoformat()),
            )
            return bool(db.execute(
                "INSERT OR IGNORE INTO episode_flights VALUES(?,?,?,?)",
                (scope, key, lease.job_id, lease.epoch),
            ).rowcount)

    def release_episode(self, lease: JobLease, key: str) -> None:
        with self._db() as db:
            db.execute("DELETE FROM episode_flights WHERE job_id=? AND epoch=? AND item_key=?",
                       (lease.job_id, lease.epoch, key))

    def cache_put(
        self,
        lease: JobLease,
        stage: str,
        key: str,
        payload: dict,
        *,
        episode_checkpoint: tuple[str, dict] | None = None,
        now: datetime | None = None,
    ) -> None:
        current = _now(now)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            scope = self._assert_lease(db, lease, current)
            if stage in _SCOPED_PERCEPTION_STAGES:
                db.execute(
                    "INSERT OR REPLACE INTO perception_cache(scope,stage,item_key,payload) VALUES(?,?,?,?)",
                    (scope, stage, key, json.dumps(payload, separators=(",", ":"))),
                )
                if episode_checkpoint is not None:
                    episode, checkpoint = episode_checkpoint
                    self._write_checkpoint(db, lease.job_id, "perception", episode, checkpoint)
                    db.execute("UPDATE jobs SET current_stage='perception' WHERE job_id=?", (lease.job_id,))
                return
            db.execute(
                "INSERT OR REPLACE INTO cache(item_key,stage,schema_version,payload) "
                "VALUES(?,?,'2',?)",
                (key, stage, json.dumps(payload, separators=(",", ":"))),
            )

    def cache_get(self, stage: str, key: str, *, scope: str | None = None) -> dict | None:
        with self._db() as db:
            if stage in _SCOPED_PERCEPTION_STAGES:
                row = db.execute(
                    "SELECT payload FROM perception_cache WHERE scope=? AND stage=? AND item_key=?",
                    (scope, stage, key),
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT payload FROM cache WHERE item_key=? AND stage=? AND schema_version='2'",
                    (key, stage),
                ).fetchone()
        return json.loads(row["payload"]) if row else None

    def statistics(self, job_id: str, *, now: datetime | None = None) -> ProcessingStatistics:
        current = _now(now)
        job = self.get(job_id)
        with self._db() as db:
            row = db.execute(
                "SELECT first_started_at,finished_at FROM jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            checkpoints = db.execute(
                "SELECT stage,item_key,payload FROM checkpoints WHERE job_id=? ORDER BY rowid",
                (job_id,),
            ).fetchall()
            budgets = db.execute(
                "SELECT kind,item_key FROM budget WHERE job_id=? ORDER BY rowid", (job_id,)
            ).fetchall()
            attempts = {
                item["logical_call_id"]: item["count"]
                for item in db.execute(
                    "SELECT logical_call_id,count FROM attempts WHERE job_id=?", (job_id,)
                ).fetchall()
            }
            model_attempts = read_attempts(db, job_id)
        usage: dict[str, dict[str, int]] = {}
        for (_, call_id, _), reported in model_attempts.items():
            totals = usage.setdefault(call_id, {})
            for metric in ("input_tokens", "output_tokens"):
                if reported.get(metric) is not None:
                    totals[metric] = totals.get(metric, 0) + reported[metric]
        calls = []
        for item in budgets:
            role = CALL_ROLES.get(item["kind"])
            if role is None:
                continue
            profile = job.snapshot.config.profiles[job.snapshot.config.roles[role]]
            reported = usage.get(item["item_key"], {})
            calls.append(
                ModelCallStatistic(
                    role=role,
                    logical_call_id=item["item_key"],
                    transport_attempts=attempts.get(item["item_key"], 0),
                    configured_model=profile.model,
                    input_tokens=reported.get("input_tokens"),
                    output_tokens=reported.get("output_tokens"),
                )
            )
        stages = []
        for item in checkpoints:
            payload = json.loads(item["payload"])
            stages.append(
                StageStatistic(
                    stage=f"{item['stage']}:{item['item_key']}",
                    elapsed_ms=payload.get("elapsed_ms", 0),
                    cache_hit=payload.get("cache_hit", False),
                )
            )
        end = datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else current
        started = datetime.fromisoformat(row["first_started_at"]) if row["first_started_at"] else end
        return ProcessingStatistics(
            queue_wait_ms=max(0, int((started - job.created_at).total_seconds() * 1000)),
            elapsed_ms=max(0, int((end - job.created_at).total_seconds() * 1000)),
            stages=tuple(stages),
            calls=tuple(calls),
            render_attempts=sum(item["kind"] in {"render", "fallback_render"} for item in budgets),
            recovery_rounds=sum(item["kind"] == "recovery" for item in budgets),
        )

    @staticmethod
    def _copy_checked(source: Path, target: Path, expected_hash: str) -> tuple[str, int]:
        digest = hashlib.sha256()
        size = 0
        with source.open("rb") as original, target.open("wb") as output:
            while chunk := original.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            output.flush()
            os.fsync(output.fileno())
        if digest.hexdigest() != expected_hash:
            raise ValueError("delivery artifact hash differs from validated clip")
        return digest.hexdigest(), size

    def publish_success(
        self,
        lease: JobLease,
        clip: BundleRenderedClip,
        technical: TechnicalReport,
        quality: BundleQualityReport | None = None,
        *,
        statistics: ProcessingStatistics | None = None,
        now: datetime | None = None,
    ) -> BundleJobManifest:
        current = _now(now)
        job = self.get(lease.job_id)
        modern = job.pipeline in (OUTPUT_FIRST_PIPELINE, ENHANCED_PIPELINE)
        if (
            technical.verdict != "pass"
            or clip.bundle_hash != job.bundle.bundle_hash
            or clip.render_map.segments[-1].output_end_ms != clip.duration_ms
        ):
            raise ValueError("delivery requires a matching technically verified clip")
        used_ids = tuple(dict.fromkeys(item.episode_id for item in clip.render_map.segments))
        actual_duration = clip.duration_ms
        if modern:
            if technical.audio_presentation is None:
                raise ValueError("delivery requires a verified audio presentation")
            actual_duration = max(technical.video_presentation.end_ms,
                                  technical.audio_presentation.end_ms)
            if actual_duration > 180_000:
                raise ValueError("delivery exceeds the 180 second limit")
            source_ids = {episode.episode_id: (episode.episode_index, episode.asset.sha256)
                          for episode in job.bundle.episodes}
            if len(used_ids) < 2 or any(
                source_ids.get(item.episode_id) != (item.episode_index, item.source_hash)
                for item in clip.render_map.segments
            ):
                raise ValueError("delivery must use at least two matching source episodes")
        elif (quality is None or quality.verdict != "pass" or
              quality.candidate_id != clip.candidate_id or quality.bundle_hash != clip.bundle_hash):
            raise ValueError("legacy delivery requires a matching semantic pass")
        if not clip.media.path.resolve().is_relative_to(self.root):
            raise ValueError("delivery clip must be a managed artifact")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._assert_lease(db, lease, current)
            export_path = self._export_path(db, job, used_ids)
        delivery_started = time.perf_counter()
        parent = export_path.parent
        parent.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix=f".delivery-{job.job_id}-", dir=parent) as temporary:
            stage = Path(temporary)
            staged_video = stage / "clip.mp4"
            digest, size = self._copy_checked(
                clip.media.path, staged_video, clip.media.sha256
            )
            video = ManifestFile(
                name="clip.mp4", path=export_path, sha256=digest, mime_type="video/mp4", size_bytes=size,
            )
            manifest = BundleJobManifest(
                job_id=lease.job_id,
                status="succeeded",
                bundle_hash=job.bundle.bundle_hash,
                source_episodes=job.bundle.episodes,
                used_episode_ids=used_ids,
                clip_hash=clip.media.sha256,
                config_snapshot=job.snapshot,
                files=(video,),
                actual_duration_ms=actual_duration,
                video_encoder=clip.video_encoder,
                statistics=statistics or ProcessingStatistics(),
            )
            # Record ownership before making the MP4 visible, so crash cleanup can
            # distinguish our partial publication from a user's replacement.
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                self._assert_lease(db, lease, _now(now))
                saved = db.execute(
                    "SELECT payload FROM checkpoints WHERE job_id=? AND stage='delivery' "
                    "AND item_key='installing'", (job.job_id,),
                ).fetchone()
                installing = json.loads(saved["payload"]) if saved else {}
                # A retry can inherit half-installed sidecars from the old publisher.
                for ext in (".json", ".srt"):
                    sidecar = export_path.with_suffix(ext)
                    record = installing.pop(sidecar.name, None)
                    if record:
                        remove_owned_file(sidecar, record["identity"], record["sha256"])
                if not os.path.lexists(export_path):
                    installing[export_path.name] = {"identity": file_identity(staged_video), "sha256": digest}
                self._write_checkpoint(db, job.job_id, "delivery", "installing", installing)
            with self._db() as db, ExitStack() as rollback:
                db.execute("BEGIN IMMEDIATE")
                finished = _now(now)
                self._assert_lease(db, lease, finished)
                self._install_artifact(staged_video, export_path, digest, rollback)
                self._write_checkpoint(db, lease.job_id, "delivery", "mp4", {
                    "elapsed_ms": int((time.perf_counter() - delivery_started) * 1000),
                    "timing_status": "succeeded",
                })
                db.execute(
                    "UPDATE jobs SET status='succeeded',current_stage='finished',manifest_json=?,"
                    "finished_at=?,lease_owner=NULL,lease_until=NULL WHERE job_id=?",
                    (manifest.model_dump_json(), finished.isoformat(), lease.job_id),
                )
                db.execute(
                    "DELETE FROM encoding WHERE job_id=? AND epoch=?", (job.job_id, lease.epoch)
                )
                db.execute(
                    "DELETE FROM checkpoints WHERE job_id=? AND stage='delivery' AND item_key IN ('prepared','installing')",
                    (job.job_id,),
                )
                db.execute(
                    "UPDATE cache SET payload=json_set(json_remove(payload,'$.subtitle'),'$.media.path',?) "
                    "WHERE stage IN ('render','output-render') AND json_valid(payload) "
                    "AND json_extract(payload,'$.bundle_hash')=? AND json_extract(payload,'$.media.sha256')=?",
                    (str(export_path), clip.bundle_hash, clip.media.sha256),
                )
                # An old render may already have a private working subtitle.
                work_dir = self.root / "work" / job.job_id / "subtitles" / str(lease.epoch)
                if clip.subtitle is not None and clip.subtitle.path.parent == work_dir:
                    db.execute(
                        "INSERT INTO subtitle_cleanup(job_id,epoch,filename,sha256) VALUES(?,?,?,?)",
                        (job.job_id, lease.epoch, clip.subtitle.path.name, clip.subtitle.sha256),
                    )
                db.commit()
                rollback.pop_all()
        reclaim_subtitles(self, job.job_id)
        reclaim_perception(self, job.batch_id or job.job_id)
        reclaim_inputs(self, job.batch_id or job.job_id)
        return manifest

    @staticmethod
    def _title(db: sqlite3.Connection, job: JobRecord) -> str:
        original = job.bundle.episodes[0].asset.original_name
        if job.batch_id:
            original = db.execute(
                "SELECT first_filename FROM batches WHERE batch_id=?", (job.batch_id,)
            ).fetchone()[0]
        return drama_title(original)

    def download_filename(self, job_id: str) -> str:
        job = self.get(job_id)
        with self._db() as db:
            title = self._title(db, job)
        return clip_filename(title, job.bundle, (job.manifest or {}).get("used_episode_ids"))

    def _export_path(
        self, db: sqlite3.Connection, job: JobRecord, used_ids: tuple[str, ...] | None,
        *, allocate: bool = True,
    ) -> Path:
        """Called inside the writer transaction so concurrent workers share one batch folder."""
        title = self._title(db, job)
        submission = job.batch_id or job.job_id
        row = db.execute(
            "SELECT folder FROM delivery_folders WHERE submission=?", (submission,)
        ).fetchone()
        if allocate:
            self.finished_root.mkdir(exist_ok=True)
        if row:
            folder = self.finished_root / row["folder"]
        elif not allocate:
            raise FileNotFoundError(submission)
        else:
            number = 1
            folder = self.finished_root / title
            while folder.exists() or db.execute(
                "SELECT 1 FROM delivery_folders WHERE folder=?", (folder.name,)
            ).fetchone():
                number += 1
                folder = self.finished_root / f"{title}（第{number}批）"
            db.execute("INSERT INTO delivery_folders VALUES(?,?)", (submission, folder.name))
        if folder.resolve() != folder or folder.parent != self.finished_root:
            raise FileNotFoundError("invalid export folder")
        return folder / clip_filename(title, job.bundle, used_ids)

    @staticmethod
    def _install_artifact(staged: Path, target: Path, sha256: str, rollback: ExitStack) -> None:
        """Create without overwriting. Identical bytes can survive a previously interrupted commit."""
        original = file_identity(staged)

        if target.resolve() != target:
            raise FileExistsError(target)
        try:
            if os.name == "nt":
                staged.rename(target)
            else:
                os.link(staged, target)
        except FileExistsError:
            if not target.is_file() or target.resolve() != target:
                raise
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                    raise
        else:
            rollback.callback(remove_owned_file, target, original, sha256)

    def export_finished(self) -> Iterator[Path]:
        with self._db() as db:
            rows = db.execute(
                "SELECT job_id FROM jobs WHERE status='succeeded' ORDER BY created_at, rowid"
            ).fetchall()
        for row in rows:
            try:
                yield self.artifact_path(row["job_id"], "clip.mp4")
            except FileNotFoundError:
                continue

    def expected_artifact_path(self, job: JobRecord, name: str) -> Path:
        """Resolve a registered submission without creating folders or restoring moved files."""
        if name not in {"clip.mp4", "clip.srt", "manifest.json"}:
            raise FileNotFoundError(name)
        if job.status != "succeeded" or not job.manifest:
            raise FileNotFoundError(name)
        files = {item["name"]: item for item in job.manifest["files"]}
        if "clip.mp4" not in files or (name != "manifest.json" and name not in files):
            raise FileNotFoundError(name)
        with self._db() as db:
            if db.execute("SELECT 1 FROM retired_deliveries WHERE job_id=?", (job.job_id,)).fetchone():
                raise FileNotFoundError(name)
            video = self._export_path(db, job, job.manifest.get("used_episode_ids"), allocate=False)
        path = video.with_suffix(Path(name).suffix)
        if path.resolve() != path:
            raise FileNotFoundError(name)
        return path

    def artifact_path(self, job_id: str, name: str) -> Path:
        job = self.get(job_id)
        path = self.expected_artifact_path(job, name)
        if not path.is_file():
            raise FileNotFoundError(name)
        if name == "manifest.json":
            try:
                on_disk = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError):
                raise FileNotFoundError(name) from None
            if on_disk != job.manifest:
                raise FileNotFoundError(name)
        else:
            entry = next(item for item in job.manifest["files"] if item["name"] == name)
            with path.open("rb") as stream:
                if (entry["size_bytes"] != os.fstat(stream.fileno()).st_size or
                        hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]):
                    raise FileNotFoundError(name)
        return path
