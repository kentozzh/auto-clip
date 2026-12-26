"""Run the enhanced queue against synthetic originals, controlled replies and real FFmpeg."""

import asyncio
import hashlib
from pathlib import Path

import av
import pytest
from fastapi.testclient import TestClient

from auto_clip.api import create_app
from auto_clip.enhanced import boundaries
from auto_clip.jobs import output_first
from auto_clip.jobs.runner import run_job
from auto_clip.jobs.store import ENHANCED_PIPELINE, JobStore
from auto_clip.media.timeline import MediaError
from auto_clip.providers.base import CallResult
from auto_clip.providers.registry import ProviderRegistry
from tests.fixtures.build_media import build_media
from tests.integration.test_bundle_job import snapshot, uploads


def _proposal(ending):
    return {"segments": [
        {"first": "ep-1:v1", "last": "ep-1:v2"},
        {"first": "ep-2:v1", "last": ending},
    ]}


@pytest.mark.parametrize("scenario", [
    "enhanced", "render_failure", "technical_failure", "one_render", "one_candidate",
])
def test_enhanced_worker_publishes_only_the_verified_winner(
    tmp_path, config_data, write_config, credentials, monkeypatch, scenario,
):
    from auto_clip.jobs import enhanced_delivery

    if scenario == "one_render":
        config_data["budgets"] = {"renders": 1}
    if scenario == "one_candidate":
        config_data["output"] = {"max_candidates": 1}
    config = snapshot(config_data, write_config, credentials).with_editing_strategy("enhanced")
    store = JobStore(tmp_path / "jobs")
    # Different FPS produces two distinct video hashes while retaining the same edit boundaries.
    data = [
        build_media(tmp_path / f"{fps}.mov", duration=70, fps=fps, audio=False).read_bytes()
        for fps in (5, 10)
    ]
    job_id = store.submit_uploads(uploads(*data), config, pipeline=ENHANCED_PIPELINE)
    calls = []
    monkeypatch.setattr(boundaries, "_recognize", lambda *args: ())

    class Backend:
        async def generate(self, request, profile, context):
            if request.role == "episode_understanding":
                payload = {"observations": [
                    {"start_ms": 0, "end_ms": 1000, "description": "A conflict develops."},
                    {"start_ms": 62000, "end_ms": 65000, "description": "An order."},
                    {"start_ms": 66000, "end_ms": 68000, "description": "A direct reaction."},
                ]}
            else:
                calls.append(context.logical_call_id)
                if context.logical_call_id == "plan:1":
                    payload = {"candidates": [_proposal("ep-2:v2")]}
                else:
                    assert context.logical_call_id == "enhance:1"
                    assert request.payload["actual_plan_ms"] == 130000
                    assert request.payload["scenes"] and not request.media
                    payload = {
                        "required": ["ep-2:v3"], "ending": "ep-2:v3",
                        "candidates": [_proposal("ep-2:v3")],
                    }
            return CallResult(data=payload, configured_model=profile.model)

    renders = []
    verified = {}
    render = output_first.render_bundle_clip
    inspect = enhanced_delivery.check_bundle_technical

    def render_or_fail(media, plan, *args, **kwargs):
        renders.append(plan.duration_ms)
        if scenario == "render_failure" and plan.duration_ms == 133000:
            raise MediaError("media_failed", "synthetic enhanced encoding failure")
        return render(media, plan, *args, **kwargs)

    def inspect_or_fail(clip, plan, *args, **kwargs):
        report = inspect(clip, plan, *args, **kwargs)
        assert report.verdict == "pass"
        if scenario == "technical_failure" and plan.duration_ms == 133000:
            return report.model_copy(update={"verdict": "fail"})
        verified[plan.duration_ms] = clip.media.sha256
        return report

    monkeypatch.setattr(output_first, "render_bundle_clip", render_or_fail)
    monkeypatch.setattr(enhanced_delivery, "check_bundle_technical", inspect_or_fail)
    job = asyncio.run(run_job(
        job_id, store,
        registry_factory=lambda snap: ProviderRegistry(snap, factories={"gemini": lambda *_: Backend()}),
    ))
    assert job.status == "succeeded", job.reason
    single = scenario in {"one_render", "one_candidate"}
    assert calls == (["plan:1"] if single else ["plan:1", "enhance:1"])
    assert store.budget_used(job_id, "enhancement") == int(not single)
    if single:
        assert renders == [130000]
    elif scenario == "enhanced":
        assert renders == [133000]
        assert any(s["stage"] == "event_review:1" for s in job.manifest["statistics"]["stages"])
    else:
        assert renders == [133000, 130000]
    assert store.budget_used(job_id, "render") == len(renders)
    delivery = store.get_checkpoint(job_id, "enhanced", "delivery")["value"]
    summary = delivery["summary"]
    client = TestClient(create_app(store, snapshot_loader=lambda: config))
    public = client.get(f"/jobs/{job_id}").json()["enhancement"]
    assert public["outcome"] == summary["outcome"]
    assert public["changed_segments"] == summary["changed_segments"]
    assert public["base_episode_count"] == public["delivered_episode_count"] == 2
    assert public["input_episode_count"] == 2 and public["confirmed_dialogue_count"] == 0
    assert "localization" not in public and "coverage_by_candidate" not in public
    assert store.history(limit=1, offset=0)["jobs"][0]["enhancement"] == public
    assert not {"dialogue", "plan", "intent", "episodes", "report"} & set(public)
    if scenario == "enhanced":
        assert public["story"]["supported_ending"] is False
        assert public["story"]["chain_count"] == 0
        assert summary["outcome"] == "enhanced"
        assert public["event_review"] == "matched" and public["event_count"] == 4
        assert len(delivery["event_review"]["events"]) == 4
        assert "events" not in public
        assert summary["changed_segments"] == [2]
    elif scenario in {"render_failure", "technical_failure"}:
        assert "story" not in public
        assert summary["outcome"] == "fallback" and summary["fallback_reason"]
    assert delivery["report"]["verdict"] == "pass"
    final_ms = 133000 if scenario == "enhanced" else 130000
    parts = delivery["plan"]["render_map"]["segments"]
    assert [p["source_end_ms"] for p in parts] == [65000, final_ms - 65000]
    assert job.manifest["actual_duration_ms"] == final_ms
    path = store.artifact_path(job_id, "clip.mp4")
    assert list(store.finished_root.rglob("*.mp4")) == [path]
    assert Path(job.manifest["files"][0]["path"]) == path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == verified[final_ms] == delivery["sha256"] == job.manifest["clip_hash"]
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        assert stream.duration * stream.time_base * 1000 == final_ms
