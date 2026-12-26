"""Upgrade fixtures for the old global stage cache."""

import json
import sqlite3

import pytest


@pytest.fixture
def db():
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript("""
        CREATE TABLE jobs(job_id TEXT PRIMARY KEY, batch_id, status, pipeline,
                          bundle_json, snapshot_json);
        CREATE TABLE checkpoints(job_id, stage, item_key, payload,
                                 PRIMARY KEY(job_id,stage,item_key));
        CREATE TABLE cache(item_key TEXT PRIMARY KEY, stage, schema_version TEXT, payload);
        CREATE TABLE perception_cache(scope, stage, item_key, payload,
                                      PRIMARY KEY(scope,stage,item_key));
        CREATE TABLE perception_work(job_id TEXT PRIMARY KEY, scope TEXT NOT NULL);
        CREATE TABLE perception_pins(scope, job_id, PRIMARY KEY(scope,job_id));
    """)
    try:
        yield connection
    finally:
        connection.close()


def add_job(db, job, status, source, *, batch=None, pipeline="output-first-1"):
    bundle = {"episodes": [{"episode_id": "ep1", "asset": {"sha256": source}}]}
    db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?)", (
        job, batch, status, pipeline, json.dumps(bundle), "{}",
    ))


def rows(db, query):
    return {tuple(row) for row in db.execute(query)}


def test_upgrade_preserves_keys_for_active_scopes_and_pins_original_work(db, tmp_path):
    from auto_clip.jobs.perception_migration import migrate_perception_cache

    source = "a" * 64
    other = "b" * 64
    add_job(db, "owner", "succeeded", source)
    add_job(db, "paused", "paused", source)
    add_job(db, "sibling", "succeeded", source, batch="batch")
    add_job(db, "queued", "queued", other, batch="batch")
    add_job(db, "old-pipeline", "running", source, pipeline="legacy")
    add_job(db, "dead", "processing_failed", "c" * 64)
    for job in ("owner", "dead"):
        (tmp_path / "work" / job / "perception").mkdir(parents=True)
    artifact = tmp_path / "work" / "owner" / "perception" / "proxy.mp4"
    artifact.touch()
    payload = json.dumps({"media": {"source": {"sha256": source}, "proxy": {
        "path": str(artifact)
    }}}, indent=2)
    key = "original-global-model-key"
    run_key = "diagnostic-run-key"
    other_payload = json.dumps({"media": {"source": {"sha256": other}}})
    legacy_payload = json.dumps({"evidence": {"source_hash": source}})
    legacy_key = "original-legacy-model-key"
    db.executemany("INSERT INTO cache VALUES(?,?,'2',?)", [
        (key, "output-perception", payload),
        (run_key, "output-perception", other_payload),
        (legacy_key, "perception", legacy_payload),
        ("dead-key", "output-perception",
         json.dumps({"media": {"source": {"sha256": "c" * 64}}})),
        ("plan", "planning", "original planning payload"),
    ])

    migrate_perception_cache(db, tmp_path)

    assert rows(db, "SELECT scope,stage,item_key,payload FROM perception_cache") == {
        ("paused", "output-perception", key, payload),
        ("batch", "output-perception", key, payload),
        ("batch", "output-perception", run_key, other_payload),
        ("old-pipeline", "perception", legacy_key, legacy_payload),
    }
    assert rows(db, "SELECT * FROM perception_pins") == {("batch", "owner"), ("paused", "owner")}
    assert {("owner", "owner"), ("dead", "dead")} <= rows(db, "SELECT * FROM perception_work")
    assert rows(db, "SELECT item_key,payload FROM cache") == {("plan", "original planning payload")}


def test_upgrade_preserves_historical_checkpoint_key_and_skips_incompatible_rows(
    db, tmp_path
):
    from auto_clip.jobs.perception_migration import migrate_perception_cache

    for job in ("saved", "incompatible", "wrong-stage", "excluded"):
        add_job(db, job, "paused", "a" * 64)
        checkpoint = {"cache_key": job}
        if job == "excluded":
            checkpoint["excluded"] = "input_invalid"
        db.execute("INSERT INTO checkpoints VALUES(?,'perception','ep1',?)",
                   (job, json.dumps(checkpoint)))
    old_path = tmp_path / "work" / "archived" / "perception" / "missing.wav"
    payload = json.dumps({"media": {"audio": {"path": str(old_path)}}}, indent=2)
    db.executemany("INSERT INTO cache VALUES(?,?,?,?)", [
        ("saved", "output-perception", "2", payload),
        ("incompatible", "output-perception", "1", "{}"),
        ("wrong-stage", "perception", "2", "{}"),
        ("excluded", "output-perception", "2", "{}"),
    ])

    migrate_perception_cache(db, tmp_path)

    assert rows(db, "SELECT scope,item_key,payload FROM perception_cache") == {
        ("saved", "saved", payload),
    }
    assert rows(db, "SELECT * FROM cache") == set()


def test_pre_batch_store_reopen_keeps_foreign_keyframes_until_last_consumer_finishes(tmp_path):
    from auto_clip.jobs.store import JobStore

    frame = tmp_path / "work" / "producer" / "perception" / "keyframe.jpg"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"keyframe")
    source = "f" * 64
    bundle = json.dumps({"episodes": [{"episode_id": "ep1", "asset": {"sha256": source}}]})
    evidence = {"evidence": {"source_hash": source, "boundaries": {
        "keyframes": [{"media": {"path": str(frame)}}],
    }}}
    path = tmp_path / "jobs.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY, bundle_json TEXT NOT NULL, snapshot_json TEXT NOT NULL,
                bundle_hash TEXT NOT NULL, config_hash TEXT NOT NULL, status TEXT NOT NULL,
                current_stage TEXT NOT NULL, created_at TEXT NOT NULL, first_started_at TEXT,
                deadline_at TEXT NOT NULL, lease_owner TEXT, lease_until TEXT,
                epoch INTEGER NOT NULL DEFAULT 0, manifest_json TEXT, reason TEXT
            );
            CREATE TABLE cache(item_key TEXT PRIMARY KEY,stage TEXT NOT NULL,
                               schema_version TEXT NOT NULL,payload TEXT NOT NULL);
        """)
        for job, status in (("producer", "succeeded"), ("consumer", "running")):
            db.execute("""
                INSERT INTO jobs(job_id,bundle_json,snapshot_json,bundle_hash,config_hash,status,
                                 current_stage,created_at,deadline_at)
                VALUES(?,?,'{}','bundle','config',?,'perception','2026-10-01','2026-10-02')
            """, (job, bundle, status))
        db.execute("INSERT INTO cache VALUES('saved','perception','2',?)", (json.dumps(evidence),))

    for _ in range(2):
        store = JobStore(tmp_path)
        assert store.cache_get("perception", "saved", scope="consumer") == evidence
        assert frame.read_bytes() == b"keyframe"
        assert store.cache_get("perception", "saved", scope="producer") is None

    with sqlite3.connect(path) as db:
        db.execute("UPDATE jobs SET status='processing_failed' WHERE job_id='consumer'")
    store = JobStore(tmp_path)
    assert store.cache_get("perception", "saved", scope="consumer") is None
    assert not frame.parent.exists()
