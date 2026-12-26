import asyncio
import hashlib
from io import BytesIO
from pathlib import Path

import pytest

from auto_clip.jobs.store import EpisodeUpload, JobStore
from auto_clip.media.artifacts import artifact_stem
from auto_clip.models import MediaRef
from tests.integration.test_bundle_job import FakeOps, snapshot, uploads
from tests.unit.test_bundle_review_recovery import fixture as review_fixture


@pytest.fixture
def publication(tmp_path, config_data, write_config, credentials):
    store = JobStore(tmp_path)
    config = snapshot(config_data, write_config, credentials)
    batch = store.submit_series(
        (*uploads(), EpisodeUpload("ep-3", 3, "ep3.mp4", BytesIO(b"third"))), config
    )
    job_id = store.batch_details(batch)["jobs"][0]["job_id"]
    job = store.get(job_id)
    lease = store.claim("worker", job_id=job_id)
    clip, _, report, _, _ = review_fixture()
    work = tmp_path / "work" / job_id
    source = work / "subtitles" / str(lease.epoch) / f"{artifact_stem(clip.candidate_id)}-v1.srt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"subtitle")
    video = work / "renders" / "render.mp4"
    video.parent.mkdir()
    video.write_bytes(b"video")
    segments = tuple(
        seg.model_copy(update={"source_hash": ep.asset.sha256})
        for seg, ep in zip(clip.render_map.segments, job.bundle.episodes, strict=True)
    )
    clip = clip.model_copy(
        update={
            "bundle_hash": job.bundle.bundle_hash,
            "render_map": clip.render_map.model_copy(update={"segments": segments}),
            "media": clip.media.model_copy(
                update={"path": video, "sha256": hashlib.sha256(b"video").hexdigest()}
            ),
            "subtitle": MediaRef(
                path=source,
                sha256=hashlib.sha256(b"subtitle").hexdigest(),
                mime_type="application/x-subrip",
                kind="subtitle",
            ),
        }
    )
    return store, lease, clip, report


def test_publish_removes_only_the_delivered_work_subtitle(publication):
    store, lease, clip, report = publication
    source = clip.subtitle.path
    config = store.get(lease.job_id).snapshot
    queued = next(job for job in store.pending_job_ids() if store.get(job).status == "queued")
    assert store.get(queued).batch_id == store.get(lease.job_id).batch_id
    running = store.submit_uploads(uploads(), config, force=True)
    assert store.claim("second", job_id=running, max_active=2)
    batch = store.submit_series(uploads(), config, force=True)
    paused = store.batch_details(batch)["jobs"][0]["job_id"]
    store.pause_batch(batch)
    others = [source.with_name("other.srt"), source.parent.parent / "99" / source.name]
    for job in (queued, running, paused):
        others.append(store.root / "work" / job / "subtitles" / "1" / source.name)
    for path in others:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"subtitle")
    manifest = store.publish_success(lease, clip, report)
    published = store.artifact_path(lease.job_id, "clip.mp4")
    assert published.parent.parent == store.finished_root
    assert list(published.parent.iterdir()) == [published]
    assert [item.path for item in manifest.files] == [published]
    assert not clip.media.path.exists()
    assert not source.exists()
    assert all(path.read_bytes() == b"subtitle" for path in others)
    assert [store.get(job).status for job in (queued, running, paused)] == [
        "queued",
        "running",
        "paused",
    ]


def test_delivery_rollback_keeps_source(publication):
    store, lease, clip, report = publication

    # Fail the status change after the filesystem publication has started.
    with store._db() as db:
        db.execute("""CREATE TRIGGER fail_delivery BEFORE UPDATE OF manifest_json ON jobs
                      BEGIN SELECT RAISE(ABORT, 'export failed'); END""")
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError, match="export failed"):
        store.publish_success(lease, clip, report)
    assert JobStore(store.root).get(lease.job_id).status == "running"
    assert clip.subtitle.path.read_bytes() == b"subtitle"
    assert clip.media.path.read_bytes() == b"video"
    assert not list(store.finished_root.glob("*/*"))
    with store._db() as db:
        db.execute("DROP TRIGGER fail_delivery")
    store.publish_success(lease, clip, report)
    assert store.artifact_path(lease.job_id, "clip.mp4").read_bytes() == b"video"


def test_locked_render_cleanup_retried_even_after_user_moves_finished_video(publication, monkeypatch):
    import shutil

    store, lease, clip, report = publication
    source = clip.media.path
    remove = shutil.rmtree

    def locked(path, *args, **kwargs):
        if path == source.parent:
            raise PermissionError("open video")
        return remove(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", locked)
        store.publish_success(lease, clip, report)
    assert source.is_file()
    video = store.artifact_path(lease.job_id, "clip.mp4")
    video.rename(store.root / "taken.mp4")
    reopened = JobStore(store.root)
    assert not source.exists()
    assert list(reopened.export_finished()) == []
    assert not video.exists()


def test_optional_srt_failure_keeps_source(publication):
    store, lease, clip, report = publication
    clip.subtitle.path.write_bytes(b"changed")
    store.publish_success(lease, clip, report)
    with pytest.raises(FileNotFoundError):
        store.artifact_path(lease.job_id, "clip.srt")
    assert clip.subtitle.path.read_bytes() == b"changed"


def test_retirement_remains_final_even_if_video_returns_to_expected_path(publication):
    store, lease, clip, report = publication
    store.publish_success(lease, clip, report)
    with store._db() as db:
        db.execute("INSERT INTO retired_deliveries(job_id) VALUES(?)", (lease.job_id,))
    with pytest.raises(FileNotFoundError):
        store.artifact_path(lease.job_id, "clip.mp4")
    assert list(store.export_finished()) == []


def test_success_clears_abandoned_staging_but_protects_unrelated_files(publication):
    store, lease, clip, report = publication
    job = store.get(lease.job_id)
    used = tuple(seg.episode_id for seg in clip.render_map.segments)
    with store._db() as db:
        folder = store._export_path(db, job, used).parent
    prior = folder / f".delivery-{job.job_id}-oldstage"
    prior.mkdir(parents=True)
    (prior / "clip.mp4").write_bytes(b"partial")
    other = folder / ".delivery-another-job-oldstage"
    other.mkdir()
    (other / "clip.mp4").write_bytes(b"unrelated")
    store.publish_success(lease, clip, report)
    assert not prior.exists()
    assert (other / "clip.mp4").read_bytes() == b"unrelated"


@pytest.mark.parametrize("user_edited", [False, True])
@pytest.mark.parametrize("pause", [False, True])
def test_crashed_publication_cleanup(publication, monkeypatch, user_edited, pause):
    store, lease, clip, report = publication

    def crash_before_rollback_registered(staged, target, sha256, rollback):
        staged.rename(target)
        raise KeyboardInterrupt("simulated power loss")

    monkeypatch.setattr(store, "_install_artifact", crash_before_rollback_registered)
    with pytest.raises(KeyboardInterrupt):
        store.publish_success(lease, clip, report)
    partial, = store.finished_root.glob("*/*.mp4")
    stale_stage = partial.parent / f".delivery-{lease.job_id}-oldstage"
    stale_stage.mkdir()
    (stale_stage / "clip.srt").write_bytes(b"staged")
    if user_edited:
        partial.write_bytes(b"user replacement")
    if pause:
        store.pause_batch(store.get(lease.job_id).batch_id)
    else:
        store.finish_failure(lease, "processing_failed", "aborted retry")
    assert not stale_stage.exists()
    if user_edited:
        assert partial.read_bytes() == b"user replacement"
    else:
        assert not partial.exists()
    assert store.get_checkpoint(lease.job_id, "delivery", "installing") is None


def test_paused_publication_maintenance_spares_new_worker_after_resume(publication):
    store, lease, clip, _ = publication
    job = store.get(lease.job_id)
    used = tuple(seg.episode_id for seg in clip.render_map.segments)
    with store._db() as db:
        folder = store._export_path(db, job, used).parent
    stage = folder / f".delivery-{job.job_id}-oldstage"
    store.pause_batch(job.batch_id)
    stage.mkdir(parents=True)
    (stage / "clip.mp4").write_bytes(b"stale write")
    reopened = JobStore(store.root)
    assert not stage.exists()
    reopened.resume_batch(job.batch_id)
    assert reopened.claim("next", job_id=job.job_id)
    stage.mkdir()
    (stage / "clip.mp4").write_bytes(b"new render")
    JobStore(store.root)
    assert (stage / "clip.mp4").read_bytes() == b"new render"


def test_preexisting_shared_subtitle_is_kept_at_its_cached_path(publication):
    store, lease, clip, report = publication
    shared = store.root / "work" / "previous-job" / "renders" / clip.subtitle.path.name
    shared.parent.mkdir(parents=True)
    clip.subtitle.path.replace(shared)
    clip = clip.model_copy(update={"subtitle": clip.subtitle.model_copy(update={"path": shared})})
    store.publish_success(lease, clip, report)
    assert shared.read_bytes() == b"subtitle"
    assert not list(store.finished_root.rglob("*.srt"))


def test_locked_work_subtitle_is_retried_after_reopen(publication, monkeypatch):
    store, lease, clip, report = publication
    source = clip.subtitle.path
    unlink = Path.unlink

    def locked(path, *args, **kwargs):
        if path == source:
            raise PermissionError("open subtitle")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        store.publish_success(lease, clip, report)
        assert source.exists()
        assert store.get(lease.job_id).status == "succeeded"
    reopened = JobStore(store.root)
    assert reopened.artifact_path(lease.job_id, "clip.mp4").read_bytes() == b"video"
    assert not list(store.finished_root.rglob("*.srt"))
    assert not source.parent.parent.exists()


def test_legacy_jobs_deliver_only_video_even_with_a_trustworthy_transcript(
    tmp_path,
    config_data,
    write_config,
    credentials,
):
    from auto_clip.jobs.runner import run_job
    from auto_clip.models import Transcript

    class SpeechOps(FakeOps):
        async def perceive(self, *args):
            media, evidence = await super().perceive(*args)
            transcript = Transcript.model_validate(
                {
                    "trustworthy": True,
                    "words": [
                        {
                            "word_id": "w1",
                            "raw_text": "Hello",
                            "display_text": "Hello",
                            "confidence": 1,
                            "start_ms": 1000,
                            "end_ms": 2000,
                            "utterance_id": "u1",
                        }
                    ],
                    "utterances": [
                        {
                            "utterance_id": "u1",
                            "text": "Hello",
                            "word_ids": ["w1"],
                            "start_ms": 1000,
                            "end_ms": 2000,
                        }
                    ],
                }
            )
            return media, evidence.model_copy(update={"transcript": transcript})

    store = JobStore(tmp_path)
    config = snapshot(config_data, write_config, credentials)
    ops = SpeechOps()
    for _ in range(2):
        job = store.submit_uploads(uploads(), config, pipeline="legacy", force=True)
        assert asyncio.run(run_job(job, store, ops=ops)).status == "succeeded"
        assert not list(store.finished_root.rglob("*.srt"))
        assert not list((tmp_path / "work" / job).rglob("*.srt"))
    assert ops.calls.count(("render", 1)) == 1
