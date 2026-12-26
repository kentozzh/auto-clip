import asyncio
from dataclasses import replace

from auto_clip.editing.output_first import Observation
from auto_clip.jobs.enhanced_planning import baseline
from auto_clip.jobs.enhanced_state import Journal
from auto_clip.jobs.runner import _policy
from auto_clip.jobs.store import JobStore
from auto_clip.providers.base import CallResult
from tests.integration.test_bundle_job import snapshot, uploads
from tests.unit.test_output_first_edit import source


def sample_sources():
    return tuple(replace(source(n), observations=(
        Observation(start_ms=0, end_ms=1000, description="An argument"),
        Observation(start_ms=62000, end_ms=65000, description="An answer"),
        Observation(start_ms=66000, end_ms=68000, description="Another question"),
    )) for n in (1, 2))


def test_successful_baseline_retains_rejected_sibling_and_round_anchors(
    tmp_path, config_data, write_config, credentials,
):
    snap = snapshot(config_data, write_config, credentials).with_editing_strategy("enhanced")
    store = JobStore(tmp_path)
    job = store.submit_uploads(uploads(), snap, pipeline="enhanced-1")
    lease = store.claim("test", job_id=job)
    journal = Journal(store, lease)
    sources = sample_sources()
    calls = []

    class Registry:
        def resolve(self, *args):
            return self

        async def generate(self, request, profile, context):
            calls.append(context.logical_call_id)
            assert "starts an investigation" not in request.prompt
            return CallResult(data={"candidates": [
                {"segments": []},
                {"segments": [{"first": f"ep-{i}:v1", "last": f"ep-{i}:v2"} for i in (1, 2)]},
            ]}, configured_model=profile.model)

    async def replay():
        return await baseline(journal, Registry(), None, sources, _policy(snap))

    first, = asyncio.run(replay())
    assert first.plan.duration_ms == 130000
    assert first.plan.candidate_id == "candidate-2" and first.anchors[1].last == "ep-2:v2"
    assert asyncio.run(replay()) == (first,)
    assert calls == ["plan:1"]
