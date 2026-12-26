"""Move the old global episode cache into its remaining submission scopes."""

import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def _needed_keys(db: sqlite3.Connection) -> tuple[dict, dict]:
    by_source, by_checkpoint = defaultdict(set), defaultdict(set)
    for episode in db.execute("""
        WITH active(scope) AS (
            SELECT DISTINCT COALESCE(batch_id, job_id) FROM jobs
            WHERE status IN ('queued','running','paused')
        )
        SELECT active.scope, j.pipeline, json_extract(e.value,'$.asset.sha256') AS source,
               CASE WHEN json_valid(c.payload) THEN json_extract(c.payload,'$.cache_key') END AS key,
               CASE WHEN json_valid(c.payload) THEN json_extract(c.payload,'$.excluded') END AS excluded
        FROM active JOIN jobs j ON COALESCE(j.batch_id,j.job_id)=active.scope
        JOIN json_each(CASE WHEN json_valid(j.bundle_json) THEN j.bundle_json END,'$.episodes') e
        LEFT JOIN checkpoints c ON c.job_id=j.job_id AND c.stage='perception'
                               AND c.item_key=json_extract(e.value,'$.episode_id')
    """):
        if episode["excluded"]:
            continue
        stage = "perception" if episode["pipeline"] == "legacy" else "output-perception"
        if episode["source"]:
            by_source[stage, episode["source"]].add(episode["scope"])
        if episode["key"]:
            by_checkpoint[stage, episode["key"]].add(episode["scope"])
    return by_source, by_checkpoint


def _work_owner(raw: str | None, work: Path) -> str | None:
    if not isinstance(raw, str):
        return None
    path = Path(raw)
    if not path.is_relative_to(work):
        return None
    parts = path.relative_to(work).parts
    if len(parts) >= 2 and parts[1] == "perception" and ".." not in parts:
        return parts[0]
    return None


def migrate_perception_cache(db: sqlite3.Connection, root: Path) -> None:
    """Run once in the schema upgrade transaction, before the first cleanup."""
    db.execute("""
        INSERT INTO perception_work(job_id,scope)
        SELECT job_id,COALESCE(batch_id,job_id) FROM jobs
    """)
    if not db.execute(
        "SELECT 1 FROM cache WHERE stage IN ('output-perception','perception') LIMIT 1"
    ).fetchone():
        return

    sources, checkpoints = _needed_keys(db)
    if sources or checkpoints:
        owners = dict(db.execute("SELECT job_id,scope FROM perception_work"))
        work = root / "work"
        # SQLite projects just these identities and paths. Frame timelines can be many
        # megabytes, so copy the original payload inside SQLite without deserializing it.
        for row in db.execute("""
            SELECT stage, item_key,
                   json_extract(payload,'$.media.source.sha256','$.evidence.source_hash',
                                '$.media.source.path','$.media.source.normalized_path',
                                '$.media.audio.path','$.media.proxy.path') AS metadata
            FROM cache WHERE stage IN ('output-perception','perception')
                       AND schema_version='2' AND json_valid(payload)
        """):
            source, legacy_source, *paths = json.loads(row["metadata"])
            stage, key = row["stage"], row["item_key"]
            scopes = set(checkpoints.get((stage, key), ()))
            scopes.update(sources.get((stage, source or legacy_source), ()))
            if not scopes:
                continue
            db.executemany("""
                INSERT INTO perception_cache(scope,stage,item_key,payload)
                SELECT ?,stage,item_key,payload FROM cache WHERE item_key=?
            """, ((scope, key) for scope in scopes))
            if stage == "perception":
                paths.extend(frame[0] for frame in db.execute("""
                    SELECT json_extract(frame.value,'$.media.path')
                    FROM cache, json_each(cache.payload,'$.evidence.boundaries.keyframes') frame
                    WHERE cache.item_key=? AND frame.type='object'
                """, (key,)))
            artifact_owners = {_work_owner(path, work) for path in paths} & owners.keys()
            db.executemany("INSERT OR IGNORE INTO perception_pins(scope,job_id) VALUES(?,?)", (
                (scope, owner) for scope in scopes for owner in artifact_owners
                if owners[owner] != scope
            ))
    db.execute("DELETE FROM cache WHERE stage IN ('output-perception','perception')")
