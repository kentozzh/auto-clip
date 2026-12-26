"""Selective v2 content cache dependencies and artifact validation."""

import hashlib
from pathlib import Path

from auto_clip.config import freeze_config, load_config


def _snapshot(config_data, write_config, credentials):
    config_data["config_version"] = 2
    config_data["roles"]["arc_linking"] = "video_default"
    return freeze_config(load_config(write_config(config_data), credentials))


def test_perception_key_is_independent_of_planning_and_review_profiles(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.jobs.cache import link_key, perception_key, planning_key, review_key

    first = _snapshot(config_data, write_config, credentials)
    episode_key = perception_key("a" * 64, first)
    link = link_key("c" * 64, (episode_key, "second"), first)
    plan = planning_key(link, first)
    review = review_key("d" * 64, first, bundle_hash="c" * 64, candidate_id="one")
    config_data["roles"]["edit_planning"] = "editor_fast"
    planning_changed = _snapshot(config_data, write_config, credentials | {"TEST_ALT_KEY": "key"})
    assert perception_key("a" * 64, planning_changed) == episode_key
    assert link_key("c" * 64, (episode_key, "second"), planning_changed) == link
    assert planning_key(link, planning_changed) != plan
    config_data["roles"]["clip_review"] = "editor_fast"
    review_changed = _snapshot(config_data, write_config, credentials | {"TEST_ALT_KEY": "key"})
    assert perception_key("a" * 64, review_changed) == episode_key
    assert review_key("d" * 64, review_changed, bundle_hash="c" * 64, candidate_id="one") != review
    assert review_key("d" * 64, first, bundle_hash="e" * 64, candidate_id="one") != review
    assert review_key("d" * 64, first, bundle_hash="c" * 64, candidate_id="two") != review
    assert perception_key("b" * 64, first) != episode_key
    assert link_key("e" * 64, (episode_key, "second"), first) != link


def test_v1_cache_cannot_be_read_as_v2_and_corrupt_artifact_is_rejected(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.jobs.cache import CacheStore, content_key
    from auto_clip.jobs.store import JobStore

    snap = _snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path)
    from tests.integration.test_bundle_job import uploads

    store.submit_uploads(uploads(), snap)
    lease = store.claim("worker")
    cache = CacheStore(store)
    media = tmp_path / "rendered.mp4"
    media.write_bytes(b"correct")
    digest = hashlib.sha256(b"correct").hexdigest()
    key = content_key("render", {"plan": "known"})
    cache.put(
        lease, "render", key, {"media": {"path": str(media), "sha256": digest, "kind": "video"}}
    )
    assert cache.get("render", key)["media"]["sha256"] == digest
    media.write_bytes(b"wrong")
    assert cache.get("render", key) is None
    with store._db() as db:
        db.execute("UPDATE cache SET schema_version='1' WHERE item_key=?", (key,))
    media.write_bytes(b"correct")
    assert cache.get("render", key) is None
    assert content_key("render", {"plan": "known"}, schema_version="1") != key


def test_running_job_can_finish_using_a_render_hit_after_owner_reclaims_it(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.jobs.cache import CacheStore
    from auto_clip.jobs.store import JobStore
    from tests.integration.test_bundle_job import uploads

    store = JobStore(tmp_path / "data")
    config = _snapshot(config_data, write_config, credentials)
    owner = store.submit_uploads(uploads(), config)
    other = store.submit_uploads(uploads(), config, force=True)
    lease = store.claim("renderer", job_id=owner)
    source = store.root / "work" / owner / "renders" / "render.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"render")
    entry = {"media": {"path": str(source), "sha256": hashlib.sha256(b"render").hexdigest()}}
    subtitle = source.with_suffix(".srt")
    subtitle.write_bytes(b"subtitle")
    entry["subtitle"] = {"path": str(subtitle), "sha256": hashlib.sha256(b"subtitle").hexdigest()}
    cache = CacheStore(store, store.get(owner))
    cache.put(lease, "render", "key", entry)
    subtitle.unlink()
    borrowed = CacheStore(store, store.get(other)).get("render", "key")
    source.unlink()
    assert Path(borrowed["media"]["path"]).read_bytes() == b"render"
    assert borrowed.get("subtitle") is None
    assert not list(store.root.rglob("*.srt"))


def test_separate_legacy_jobs_repeat_perception_and_reuse_other_valid_stages(
    tmp_path, config_data, write_config, credentials
):
    import asyncio

    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.store import JobStore
    from tests.integration.test_bundle_job import FakeOps, uploads

    store = JobStore(tmp_path / "data")
    first_snapshot = _snapshot(config_data, write_config, credentials)
    first = store.submit_uploads(uploads(), first_snapshot, pipeline="legacy")
    assert asyncio.run(run_job(first, store, ops=FakeOps())).status == "succeeded"

    config_data["roles"]["edit_planning"] = "editor_fast"
    replanned_snapshot = _snapshot(config_data, write_config, credentials | {"TEST_ALT_KEY": "key"})
    replanned = store.submit_uploads(uploads(), replanned_snapshot, pipeline="legacy")
    replan_ops = FakeOps()
    assert asyncio.run(run_job(replanned, store, ops=replan_ops)).status == "succeeded"
    assert [name for name, _ in replan_ops.calls] == ["perceive", "perceive", "plan", "validate"]

    config_data["roles"]["edit_planning"] = "editor_default"
    config_data["roles"]["clip_review"] = "editor_fast"
    reviewed_snapshot = _snapshot(config_data, write_config, credentials | {"TEST_ALT_KEY": "key"})
    reviewed = store.submit_uploads(uploads(), reviewed_snapshot, pipeline="legacy")
    review_ops = FakeOps()
    assert asyncio.run(run_job(reviewed, store, ops=review_ops)).status == "succeeded"
    assert [name for name, _ in review_ops.calls] == ["perceive", "perceive", "validate", "review"]

    changed = store.submit_uploads(uploads(second=b"new episode"), first_snapshot, pipeline="legacy")
    changed_ops = FakeOps()
    assert asyncio.run(run_job(changed, store, ops=changed_ops)).status == "succeeded"
    assert [name for name, _ in changed_ops.calls].count("perceive") == 2
    assert {name for name, _ in changed_ops.calls} >= {
        "link",
        "plan",
        "render",
        "technical",
        "review",
    }
