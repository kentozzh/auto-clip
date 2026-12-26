"""Preserve the unmodified output-first proposal, including its exact planning round."""

from dataclasses import replace
from datetime import UTC, datetime

from auto_clip.editing.output_first import TARGET_MS
from auto_clip.enhanced.contracts import Anchor, Candidate
from auto_clip.jobs.budgets import BudgetLedger
from auto_clip.jobs.enhanced_state import Journal
from auto_clip.jobs.output_first import (
    _SHORT_PLAN_RENDER_RESERVE,
    _analysis_deadline,
    _evidence_keys,
    _plans,
)
from auto_clip.media.timeline import MediaError
from auto_clip.providers.base import CallResult, ProviderError


class RecordedPlanning:
    """Keep responses before compilation, including successful and rejected siblings.

    The shared output-first cache predates anchor retention. Use a job-local cache
    for this stage so an old hit cannot silently discard first/last/setup.
    """

    def __init__(self, journal, registry):
        self.log = journal
        self.registry = registry

    def resolve(self, profile, role):
        return self

    async def generate(self, request, profile, context):
        step = context.logical_call_id
        key = self.log.key(step, request.model_dump(mode="json"))
        row = self.log.read(step, key)
        if row is not None:
            return CallResult.model_validate(row)
        reply = await self.registry.resolve(profile, request.role).generate(request, profile, context)
        self.log.save(step, key, reply.model_dump(mode="json"))
        return reply

    def get(self, stage, key):
        # A plan-only cache omits the repair table and dialogue extensions.
        # _plans already restores complete direct:N checkpoints. If interrupted
        # before that write, recompile the journalled reply (no provider call).
        return None

    def put(self, lease, stage, key, value):
        pass


def _candidates(log, plans, attempt):
    raw = log.store.get_checkpoint(log.job.job_id, "enhanced", f"plan:{attempt}")
    details = log.store.get_checkpoint(log.job.job_id, "planning", f"direct:{attempt}")
    response = log.read(f"plan:{attempt}", raw["key"])["data"]["candidates"]
    approved = {r["repair_id"]: r for r in details.get("repair_options", ())}
    result = []
    for plan in plans:
        # Candidate IDs are positional within the original reply, not in sorted plans.
        row = response[int(plan.candidate_id.removeprefix("candidate-")) - 1]
        repair_id = row.get("repair_id")
        if repair_id:
            row = approved[repair_id]
        result.append(Candidate(
            plan=plan, anchors=tuple(Anchor.model_validate(s) for s in row["segments"]),
            round_no=attempt, repair_id=repair_id, origin="alternate" if result else "base",
        ))
    return tuple(result)


async def baseline(journal: Journal, registry, recorder, sources, policy) -> tuple[Candidate, ...]:
    lease, store = journal.lease, journal.store
    # A previously deployed 'enhanced' prompt must never leak into the safety plan.
    job = replace(journal.job, snapshot=journal.job.snapshot.with_editing_strategy("original"))
    budget = BudgetLedger(store, lease)
    key = journal.key("baseline", list(_evidence_keys(sources)))
    saved = journal.read("baseline", key)
    if saved:
        return tuple(Candidate.model_validate(row) for row in saved["candidates"])
    recorded = RecordedPlanning(journal, registry)
    args = (job, lease, store, recorded, recorded, recorder, sources, policy)
    plans, rejected, failure = await _plans(*args, 1)
    selected_round = 1
    action = (store.get_checkpoint(job.job_id, "recovery", "round:1") or {}).get("action")
    short = (
        bool(plans) and plans[0].duration_ms < TARGET_MS
        and sum(s.video_presentation.end_ms - s.video_presentation.start_ms for s in sources)
        >= TARGET_MS and datetime.now(UTC) + _SHORT_PLAN_RENDER_RESERVE < lease.deadline_at
    )
    if (not plans or short) and not action and budget.config.recovery_rounds and (
        budget.config.planning > 1 and datetime.now(UTC) < _analysis_deadline(job, lease)
    ):
        action = {"action": "replan"}
        if short:
            action["reason"] = "short_duration"
        budget.start_recovery(action)
    if action and action["action"] == "replan":
        previous = plans[0] if plans and action.get("reason") == "short_duration" else None
        revised, errors, failed = await _plans(
            *args, 2, previous_plan=previous,
            previous_errors=rejected if plans else rejected or ("No usable multi-episode plan was returned",),
        )
        if revised and (not plans or revised[0].duration_ms > plans[0].duration_ms):
            plans, selected_round = revised, 2
        if not plans:
            rejected, failure = errors, failed
    if not plans:
        if failure:
            raise ProviderError(f"Edit planning failed ({failure})", code=failure, stage="edit_planning")
        raise MediaError("candidate_invalid", "No verified cross-episode candidate")
    protected = _candidates(journal, plans, selected_round)
    journal.save("baseline", key, {
        "candidates": [item.model_dump(mode="json") for item in protected],
    })
    return protected
