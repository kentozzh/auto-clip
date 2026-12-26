import asyncio

from auto_clip.jobs.runner import run_job
from auto_clip.jobs.store import JobStore
from tests.integration.test_bundle_job import snapshot, uploads


def test_dispatch_uses_persisted_pipeline(tmp_path, config_data, write_config, credentials, monkeypatch):
    store = JobStore(tmp_path)
    original = snapshot(config_data, write_config, credentials)
    enhanced = original.with_editing_strategy("enhanced")
    old = store.submit_uploads(uploads(), enhanced)
    new = store.submit_uploads(uploads(), enhanced, pipeline="enhanced-1")
    default = store.submit_uploads(uploads(), original)
    assert len({old, new, default}) == 3

    async def enhanced_job(lease, *args):
        return "v2"

    async def base_job(lease, *args):
        return "v1"

    monkeypatch.setattr("auto_clip.jobs.enhanced.execute_enhanced", enhanced_job)
    monkeypatch.setattr("auto_clip.jobs.output_first.execute_output_first", base_job)
    for job, expected in ((old, "v1"), (new, "v2"), (default, "v1")):
        assert asyncio.run(run_job(job, store)) == expected
        with store._db() as db:
            db.execute("UPDATE jobs SET status='processing_failed' WHERE job_id=?", (job,))
