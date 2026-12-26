import asyncio

import pytest

from auto_clip.enhanced.contracts import Anchor, Candidate
from auto_clip.enhanced.decisions import build_candidates, compile_option, request_intent
from auto_clip.enhanced.scenes import build_scenes
from auto_clip.jobs.budgets import BudgetExhausted, BudgetLedger
from auto_clip.jobs.enhanced_state import Journal
from auto_clip.jobs.runner import _MeteredRegistry, _policy
from auto_clip.jobs.store import JobStore
from auto_clip.providers.base import CallResult, ProviderError
from auto_clip.providers.structured import output_validator, validate_output
from tests.integration.test_bundle_job import snapshot, uploads
from tests.integration.test_enhanced_baseline import sample_sources


def make_base(sources, policy):
    anchors = tuple(Anchor(first=f"ep-{n}:v1", last=f"ep-{n}:v2") for n in (1, 2))
    plan = compile_option(anchors, sources, "a" * 64, policy, "candidate-1")
    return Candidate(anchors=anchors, plan=plan)


@pytest.mark.parametrize("fail,replan", [(True, False), (False, False), (False, True)])
def test_advice_uses_independent_budget_resumes_and_compiles(
    tmp_path, config_data, write_config, credentials, fail, replan,
):
    snap = snapshot(config_data, write_config, credentials).with_editing_strategy("enhanced")
    store = JobStore(tmp_path)
    job = store.submit_uploads(uploads(), snap, pipeline="enhanced-1")
    lease = store.claim("test", job_id=job)
    log = Journal(store, lease)
    sources = sample_sources()
    policy = _policy(snap)
    base = make_base(sources, policy)
    calls = []

    class Registry:
        def resolve(self, *args):
            return self

        async def generate(self, request, profile, context):
            calls.append(context.logical_call_id)
            assert not request.media and len(request.payload["scenes"]) >= 2
            if fail:
                raise ProviderError("offline", stage="edit_planning", retryable=True)
            proposal = [a.model_dump(exclude_none=True) for a in base.anchors]
            proposal[-1]["last"] = "ep-2:v3"
            data = {"required": [None, "ep-2:v3", "ep-2:v3"], "ending": "ep-2:v3",
                    "redundant": ["ep-2:v3"] * 40 + ["ep-1:v1"], "links": {},
                    "opening": [], "state": "uncertain", "conflict": 7,
                    "candidates": [{"segments": []}, {"segments": proposal}]}
            validate_output(data, output_validator(request.output_schema), request.defer_item_validation)
            return CallResult(data=data, configured_model=profile.model)

    budget = BudgetLedger(store, lease)
    if replan:
        budget.start_recovery({"action": "replan"})
        base = base.model_copy(update={"repair_id": "approved-1", "round_no": 2})
    reg = _MeteredRegistry(Registry(), snap, budget)

    audit = {}

    async def generate():
        return await request_intent(log, reg, None, sources, build_scenes(sources), base, policy,
                                    audit=audit)

    intent, mode = asyncio.run(generate())
    assert (intent, mode) == asyncio.run(generate())
    assert calls == ["enhance:1"]
    assert budget.used("planning") == 0 and budget.used("enhancement") == 1
    with pytest.raises(BudgetExhausted):
        budget.reserve("enhancement", "enhance:2")
    options = build_candidates((base,), intent, sources, policy)
    if fail:
        assert mode == "provider_unavailable" and options == (base,)
    else:
        assert mode == "model" and options[1].plan.duration_ms == 133000
        assert base.plan.duration_ms == 130000
        assert intent.required == ("ep-2:v3",) and intent.redundant == ("ep-1:v1",)
        assert audit["redundant"]["over_limit"] == 9 and audit["links"]["invalid_type"]
        assert audit["candidates"]["discarded"] == 1
        assert set(audit["rejected_scalars"]) == {"opening", "state", "conflict"}
        raw = store.get_checkpoint(job, "enhanced", "intent")["value"]["reply"]["data"]
        assert len(raw["redundant"]) == 41
        if replan:
            assert options[0] == base and options[1].round_no == 2
            assert not options[1].repair_id and budget.used("recovery") == 1


@pytest.mark.parametrize("rounds", [0, 1])
def test_review_keeps_approved_baseline_and_budget_independent(
    tmp_path, config_data, write_config, credentials, monkeypatch, rounds,
):
    from auto_clip.jobs import enhanced

    config_data["budgets"] = {"recovery_rounds": rounds}
    snap = snapshot(config_data, write_config, credentials).with_editing_strategy("enhanced")
    store = JobStore(tmp_path)
    job = store.submit_uploads(uploads(), snap, pipeline="enhanced-1")
    lease = store.claim("test", job_id=job)
    log, budget = Journal(store, lease), BudgetLedger(store, lease)
    policy, sources = _policy(snap), sample_sources()
    base = make_base(sources, policy)
    if rounds:
        budget.start_recovery({"action": "replan"})
        base = base.model_copy(update={"round_no": 2, "repair_id": "approved-1"})
    monkeypatch.setattr(enhanced, "collect_dialogue", lambda *a, **kw: ())
    monkeypatch.setattr(enhanced, "inspect_cuts", lambda *a, **kw: ())

    class Backend:
        def resolve(self, *args):
            return self

        async def generate(self, request, profile, context):
            assert context.logical_call_id == "enhance:1"
            return CallResult(data={"ending": "ep-2:v3"}, configured_model=profile.model)

    args = (log, _MeteredRegistry(Backend(), snap, budget), None, None, sources, (base,), policy)
    result = asyncio.run(enhanced._review(*args))
    assert result == asyncio.run(enhanced._review(*args))
    assert result[0].selected.plan.duration_ms == 133000
    assert result[1]["mode"] == "model" and base.plan.duration_ms == 130000
    assert budget.used("recovery") == rounds and budget.used("enhancement") == 1
