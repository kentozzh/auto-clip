"""Exercise delivery against durable budgets and checkpoints without running an encoder."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from auto_clip.enhanced.contracts import Candidate, Decision
from auto_clip.enhanced.decisions import compile_option
from auto_clip.jobs import enhanced_delivery
from auto_clip.jobs.budgets import BudgetLedger
from auto_clip.jobs.enhanced_state import Journal
from auto_clip.jobs.runner import _policy
from auto_clip.jobs.store import ENHANCED_PIPELINE, JobStore
from auto_clip.media.timeline import MediaError
from auto_clip.models import MsInterval, TechnicalReport
from tests.integration.test_bundle_job import snapshot, uploads
from tests.integration.test_enhanced_baseline import sample_sources
from tests.integration.test_enhanced_intent import make_base


@pytest.fixture
def trial(tmp_path, config_data, write_config, credentials, monkeypatch):
    def create(*, archive=False, **budgets):
        config_data["budgets"] = budgets
        snap = snapshot(config_data, write_config, credentials).with_editing_strategy("enhanced")
        store = JobStore(tmp_path, require_base_render=archive)
        job = store.submit_uploads(uploads(), snap, pipeline=ENHANCED_PIPELINE)
        lease = store.claim("first", job_id=job)
        sources, policy = sample_sources(), _policy(snap)
        base = make_base(sources, policy)

        def variant(index):
            anchors = list(base.anchors)
            anchors[index] = anchors[index].model_copy(update={"last": f"ep-{index+1}:v3"})
            plan = compile_option(anchors, sources, base.plan.bundle_hash, policy, "enhanced-1")
            return Candidate(plan=plan, anchors=tuple(anchors), origin="enhanced")

        state = SimpleNamespace(
            lease=lease, budget=BudgetLedger(store, lease), base=base, proposed=variant(1),
            other=variant(0), attempts=[], cache={}, fail_base=False, stop=None, refs=(),
        )

        def checkpoint():
            return store.get_checkpoint(job, "enhanced", "render_route")

        async def render(job, lease, store, cache, ledger, plan, media, policy, work, n, deadline):
            if n == 2 and not state.fail_base and not state.refs:
                assert checkpoint()["value"]["plan"] == plan.model_dump(mode="json")
                assert deadline == lease.deadline_at - timedelta(seconds=20)
            if state.stop == "before" and plan == state.proposed.plan:
                raise asyncio.CancelledError()
            key = plan.model_dump_json()
            if key in state.cache:
                return state.cache[key], True
            ledger.reserve("render", f"render:{n}")
            state.attempts.append(plan)
            if state.fail_base and n == 1:
                raise MediaError("media_failed", "offline encoder error")
            if state.stop == "during" and plan == state.proposed.plan:
                raise asyncio.CancelledError()
            clip = SimpleNamespace(
                candidate_id=plan.candidate_id, bundle_hash=plan.bundle_hash,
                render_map=plan.render_map, media=SimpleNamespace(sha256=str(n) * 64, path=tmp_path),
            )
            state.cache[key] = clip
            if state.stop == "after" and plan == state.proposed.plan:
                raise asyncio.CancelledError()
            return clip, False

        def check(clip, plan, *args, **kwargs):
            span = MsInterval(start_ms=0, end_ms=plan.duration_ms)
            return TechnicalReport(verdict="pass", video_presentation=span,
                                   audio_presentation=span, checks=())

        monkeypatch.setattr(enhanced_delivery, "_render", render)
        monkeypatch.setattr(enhanced_delivery, "check_bundle_technical", check)
        monkeypatch.setattr(enhanced_delivery, "verify_events",
                            lambda *args: {"status": "matched", "events": []})
        monkeypatch.setattr(store, "publish_success", lambda *a, **kw: None)

        def deliver():
            log = Journal(store, state.lease)
            decision = Decision(selected=state.proposed, scores={}, reason="required",
                                changed_segments=(2,), review_ids=state.refs)
            asyncio.run(enhanced_delivery.deliver(
                log, (state.base, state.other), decision, {}, sources, {}, policy, tmp_path,
            ))
            return store.get_checkpoint(job, "enhanced", "delivery")["value"]["summary"]

        def restart():
            store.heartbeat(state.lease, lease_seconds=0)
            state.lease = store.claim("resume", job_id=job)
            state.stop = None

        state.deliver, state.restart, state.checkpoint = deliver, restart, checkpoint
        return state

    return create


@pytest.mark.parametrize("where", ["before", "during", "after"])
def test_enhanced_first_resumes_without_spending_fallback_slot(trial, where):
    case = trial()
    case.refs = ("ep-2:v3",)
    case.stop = where
    with pytest.raises(asyncio.CancelledError):
        case.deliver()
    locked = case.checkpoint()
    case.restart()
    summary = case.deliver()
    assert locked and locked == case.checkpoint()
    if where == "during":
        assert case.attempts == [case.proposed.plan, case.base.plan]
        assert summary["outcome"] == "fallback"
    else:
        assert case.attempts == [case.proposed.plan]
        assert summary["outcome"] == "enhanced"


def test_enhanced_first_never_reuses_a_different_plan_on_restart(trial):
    case = trial()
    case.refs = ("ep-2:v3",)
    case.stop = "after"
    with pytest.raises(asyncio.CancelledError):
        case.deliver()
    first = case.proposed.plan
    case.restart()
    case.proposed = case.other
    assert case.deliver()["fallback_reason"] == "render_route_conflict"
    assert case.attempts == [first, case.base.plan]


def test_enhanced_first_failed_review_renders_and_checks_base(trial, monkeypatch):
    case = trial()
    case.refs = ("ep-2:v3",)
    monkeypatch.setattr(enhanced_delivery, "verify_events",
                        lambda *_: {"status": "mismatch", "events": []})
    result = case.deliver()
    assert result["fallback_reason"] == "event_mismatch"
    assert case.attempts == [case.proposed.plan, case.base.plan]
    assert result["duration_ms"] == 130000
    assert case.budget.used("recovery") == 0


def test_limited_time_protects_base_first_even_with_evidence(trial):
    case = trial()
    case.refs = ("ep-2:v3",)
    case.lease = replace(case.lease, deadline_at=datetime.now(UTC) + timedelta(seconds=75))
    case.deliver()
    assert case.attempts[0] == case.base.plan


def test_study_archive_keeps_base_for_side_by_side_comparison(trial):
    case = trial(archive=True)
    case.refs = ("ep-2:v3",)
    assert case.deliver()["outcome"] == "enhanced"
    assert case.attempts == [case.base.plan, case.proposed.plan]


@pytest.mark.parametrize("duration", [119999, 120000, 129800, 130000, 130200])
def test_overlapping_or_short_edits_need_the_verified_base(duration):
    # Both two-segment plans allow 100 ms of mapping error on either side.
    base = SimpleNamespace(duration_ms=130000, render_map=SimpleNamespace(segments=(1, 2)))
    plan = SimpleNamespace(duration_ms=duration, render_map=base.render_map)
    decision = SimpleNamespace(selected=SimpleNamespace(plan=plan),
                               changed_segments=(2,), review_ids=("ep-2:v3",))
    assert not enhanced_delivery._can_lead_with_enhanced(base, decision)


@pytest.mark.parametrize("status", ["mismatch", "insufficient"])
def test_event_check_can_veto_an_otherwise_valid_render(trial, monkeypatch, status):
    case = trial()
    monkeypatch.setattr(enhanced_delivery, "verify_events",
                        lambda *args: {"status": status, "events": [{"id": "bad"}]})
    summary = case.deliver()
    assert summary["outcome"] == "fallback" and summary["changed_segments"] == []
    assert summary["candidate_id"] == case.base.plan.candidate_id
    assert summary["event_review"] == status and summary["fallback_reason"] == "event_" + status


@pytest.mark.parametrize("route", ["none", "zero", "replan", "enhanced_render"])
def test_optional_render_is_independent_of_baseline_recovery(trial, route):
    case = trial(recovery_rounds=int(route != "zero"))
    if route == "replan":
        case.budget.start_recovery({"action": route})
    if route == "enhanced_render":
        case.budget.start_recovery({"action": route, "plan": case.proposed.plan.model_dump(mode="json")})
    assert case.deliver()["outcome"] == "enhanced"
    assert case.budget.used("recovery") == int(route in {"replan", "enhanced_render"})
    assert case.budget.used("render") == 2
    assert case.attempts == [case.base.plan, case.proposed.plan]
    assert case.checkpoint()["value"]["base"] == case.base.plan.model_dump(mode="json")


@pytest.mark.parametrize("reason", ["time_reserve", "budget", "base_recovery"])
def test_deadline_single_render_and_base_failure_protect_the_last_slot(trial, reason):
    case = trial(renders=1 if reason == "budget" else 2)
    if reason == "time_reserve":
        case.lease = replace(case.lease, deadline_at=datetime.now(UTC) + timedelta(seconds=15))
    case.fail_base = reason == "base_recovery"
    result = case.deliver()
    assert result["fallback_reason"] == reason and result["outcome"] == "fallback"
    assert case.attempts == [case.base.plan] + ([case.other.plan] if case.fail_base else [])
    assert case.budget.used("recovery") == int(case.fail_base)
    assert case.checkpoint() is None


@pytest.mark.parametrize("where", ["before", "during", "after"])
def test_resume_reuses_verified_encoding_without_allowing_a_third_encode(trial, where):
    case = trial()
    case.stop = where
    with pytest.raises(asyncio.CancelledError):
        case.deliver()
    locked = case.checkpoint()
    case.restart()
    result = case.deliver()
    if where == "during":
        assert result["fallback_reason"] == "render_budget_exhausted"
    else:
        assert result["outcome"] == "enhanced"
    assert case.checkpoint() == locked
    assert case.attempts == [case.base.plan, case.proposed.plan]
    assert case.budget.used("render") == 2 and case.budget.used("recovery") == 0


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_rejects_different_source_intervals_under_same_candidate_id(trial, legacy):
    case = trial()
    if legacy:
        case.budget.start_recovery({
            "action": "enhanced_render", "plan": case.proposed.plan.model_dump(mode="json"),
        })
    else:
        case.stop = "before"
        with pytest.raises(asyncio.CancelledError):
            case.deliver()
    locked = case.checkpoint()
    case.restart()
    case.proposed = case.other
    result = case.deliver()
    assert result["fallback_reason"] == "render_route_conflict"
    assert result["candidate_id"] == case.base.plan.candidate_id
    assert case.checkpoint() == locked and case.attempts == [case.base.plan]
