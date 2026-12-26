"""Job-scoped, lease-fenced checkpoints. Never trust an old prompt or another window."""

from auto_clip.jobs.cache import content_key
from auto_clip.jobs.store import ENHANCED_PIPELINE, JobLease, JobStore


class Journal:
    def __init__(self, store: JobStore, lease: JobLease):
        self.store = store
        self.lease = lease
        self.job = store.get(lease.job_id)
        if self.job.pipeline != ENHANCED_PIPELINE or self.job.editing_strategy != "enhanced":
            raise ValueError("Enhanced worker requires an enhanced snapshot and pipeline")

    def key(self, step, inputs):
        return content_key(step, {
            "bundle": self.job.bundle.bundle_hash,
            "snapshot": self.job.snapshot.sha256, "inputs": inputs,
        }, schema_version=ENHANCED_PIPELINE)

    def save(self, step, key, value):
        self.store.checkpoint(self.lease, "enhanced", step, {
            "key": key, "value": value, "digest": content_key(key, value),
        })

    def read(self, step, key):
        row = self.store.get_checkpoint(self.job.job_id, "enhanced", step)
        if not row or row["key"] != key:
            return None
        if content_key(key, row["value"]) != row["digest"]:
            raise ValueError("Enhanced checkpoint corrupt")
        return row["value"]
