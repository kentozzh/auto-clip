"""Overlap retries only failed providers and keeps verified episode media scoped to the batch."""

import asyncio
from collections import Counter

import pytest
from fastapi.testclient import TestClient

from auto_clip.api import create_app
from auto_clip.config import AppConfig, freeze_config
from auto_clip.jobs.cache import CacheStore
from auto_clip.jobs.output_first import _collect
from auto_clip.jobs.runner import _policy
from auto_clip.jobs.store import JobStore
from auto_clip.media import output_first
from auto_clip.models import Transcript, TranscriptDiagnostic, Utterance, Word
from auto_clip.providers.base import CallResult, ProviderError
from tests.fixtures.build_media import build_media
from tests.integration.test_bundle_job import snapshot
from tests.integration.test_series_batch import _submit


@pytest.mark.parametrize("failure", [
    "asr", "vision", "proxy_pts", "partial_vision", "partial_cloud_asr", "partial_local_asr",
])
def test_overlapping_windows_reuse_each_successful_branch(
    tmp_path, monkeypatch, config_data, write_config, credentials, local_bailian_data, failure,
):
    snap = (
        freeze_config(AppConfig.model_validate(local_bailian_data)) if failure == "partial_local_asr"
        else snapshot(config_data, write_config, credentials)
    )
    store = JobStore(tmp_path / "store")
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    contents = [build_media(tmp_path / f"{i}.mov", duration=i + 2).read_bytes() for i in range(3)]
    assert _submit(client, 3, contents=contents).status_code == 202
    calls = Counter()
    prepare = output_first.prepare_media

    def prepare_counted(path, *args, **kwargs):
        media = prepare(path, *args, **kwargs)
        calls[media.source.duration_ms, "prepare"] += 1
        if failure == "proxy_pts" and media.source.duration_ms == 3000:
            return media.model_copy(update={
                "proxy": None,
                "analysis_warnings": ("Video proxy preparation: Proxy did not preserve source presentation timestamps",),
            })
        return media

    monkeypatch.setattr(output_first, "prepare_media", prepare_counted)

    class Backend:
        def resolve(self, profile, role):
            return self

        def check(self, branch, context):
            key = (context.logical_call_id.split(":")[0], branch)
            calls[key] += 1
            if key == ("ep-2", failure) and calls[key] == 1:
                raise ProviderError("unavailable", stage=context.role, code="provider_unavailable")

        async def transcribe(self, audio, profile, context):
            self.check("asr", context)
            transcript = Transcript(empty_reason="no_speech_detected")
            if failure in {"partial_cloud_asr", "partial_local_asr"} and (
                context.logical_call_id == "ep-2:asr" and calls["ep-2", "asr"] == 1
            ):
                transcript = Transcript(
                    words=[Word(word_id="w1", utterance_id="u1", raw_text="yes", display_text="yes",
                                confidence=1.0, start_ms=0, end_ms=200)],
                    utterances=[Utterance(utterance_id="u1", text="yes", word_ids=["w1"], start_ms=0, end_ms=200)],
                    diagnostics=[TranscriptDiagnostic(
                        code="asr_segment_rejected", message="Discarded one segment", severity="warning",
                    )],
                )
            return CallResult(data=transcript, configured_model=profile.model)

        async def generate(self, request, profile, context):
            self.check("vision", context)
            data = {"observations": [{"start_ms": 0, "end_ms": 500, "description": "Door opens."}]}
            if failure == "partial_vision" and context.logical_call_id == "ep-2:understand" and calls["ep-2", "vision"] == 1:
                data["observations"].append({})
            return CallResult(data=data, configured_model=profile.model)

    for job_id in store.pending_job_ids()[:2]:
        lease = store.claim("worker", job_id=job_id)
        job = store.get(job_id)
        records = asyncio.run(_collect(
            job, lease, store, CacheStore(store, job), Backend(), None,
            _policy(snap), store.root / "work" / job_id,
        ))
        shared = next(result for episode, result, _ in records if episode.episode_index == 2)
        assert shared is not None
        store.finish_failure(lease, "no_suitable_clip", "test window completed")

    assert calls[3000, "prepare"] == 1
    retry_asr = failure in {"asr", "partial_cloud_asr"}
    retry_vision = failure in {"vision", "partial_vision"}
    assert calls["ep-2", "asr"] == (2 if retry_asr else 1)
    assert calls["ep-2", "vision"] == (0 if failure == "proxy_pts" else 2 if retry_vision else 1)
    assert store.get_checkpoint(job_id, "perception", "ep-2")["branch_cache_hits"] == {
        "prepare": True, "asr": not retry_asr, "vision": retry_asr or failure == "partial_local_asr",
    }
    if failure == "partial_local_asr":
        assert shared.transcript.words and "Discarded one segment" in shared.diagnostics
    elif failure != "proxy_pts":
        assert shared.observations and not shared.diagnostics


def test_expired_episode_claim_is_reclaimed_and_old_worker_cannot_release_it(
    tmp_path, config_data, write_config, credentials,
):
    from datetime import UTC, datetime, timedelta

    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path / "store")
    client = TestClient(create_app(store, snapshot_loader=lambda: snap))
    batch = _submit(client, 3).json()["batch_id"]
    first_job = store.pending_job_ids()[0]
    old = store.claim("old", job_id=first_job)
    assert store.claim_episode(old, "episode")
    assert not store.claim_episode(old, "episode")
    with store._db() as db:
        expired = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
        db.execute("UPDATE jobs SET lease_until=? WHERE job_id=?", (expired, first_job))
    new = store.claim("new", job_id=first_job)
    assert store.claim_episode(new, "episode")
    store.release_episode(old, "episode")
    assert not store.claim_episode(new, "episode")
    # A sibling can still be in flight when a completed provider has already
    # persisted its text. No combined episode checkpoint exists in this case.
    store.cache_put(new, "output-vision", "branch", {"notes": [], "warnings": []})
    store.pause_batch(batch)
    with store._db() as db:
        assert db.execute("SELECT count(*) FROM episode_flights").fetchone()[0] == 0
    assert store.cache_get("output-vision", "branch", scope=batch) is None
    store.resume_batch(batch)
    assert store.cache_get("output-vision", "branch", scope=batch) == {"notes": [], "warnings": []}
