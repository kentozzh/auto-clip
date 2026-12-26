"""Durable logical-call, render and transport-attempt allowances."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal

from auto_clip.config import LongformBudgetConfig

if TYPE_CHECKING:
    from auto_clip.jobs.store import JobLease, JobStore

BudgetKind = Literal[
    "asr", "understanding", "arc_linking", "planning", "review", "render", "recovery", "enhancement",
]


class BudgetExhausted(RuntimeError):
    """A job cannot start another operation of this category."""


class BudgetLedger:
    def __init__(self, store: JobStore, lease: JobLease):
        self.store = store
        self.lease = lease
        self.config = store.get(lease.job_id).snapshot.config.budgets
        if not isinstance(self.config, LongformBudgetConfig):
            raise TypeError("budget ledger requires v2 longform configuration")

    def _limit(self, kind: BudgetKind) -> int:
        if kind == "enhancement":
            from auto_clip.jobs.store import ENHANCED_PIPELINE

            return int(self.store.get(self.lease.job_id).pipeline == ENHANCED_PIPELINE)
        name = {"understanding": "understanding", "render": "renders"}.get(kind, kind)
        if kind == "recovery":
            name = "recovery_rounds"
        count = getattr(self.config, name)
        if kind in {"asr", "understanding"}:
            count = min(count, len(self.store.get(self.lease.job_id).bundle.episodes))
        return count

    def reserve(self, kind: BudgetKind, key: str, *, now: datetime | None = None) -> int:
        return self.store.reserve_budget(self.lease, kind, key, self._limit(kind), now=now)

    def used(self, kind: BudgetKind) -> int:
        return self.store.budget_used(self.lease.job_id, kind)

    def start_recovery(self, action: dict) -> None:
        self.store.start_recovery(self.lease, action, self._limit("recovery"))

    def next_transport_attempt(
        self, logical_call_id: str, *, now: datetime | None = None, max_attempts: int = 2
    ) -> int:
        return self.store.next_transport_attempt(
            self.lease, logical_call_id, now=now, max_attempts=max_attempts
        )

    def remaining_recovery(self):
        from auto_clip.models import RecoveryBudget

        return RecoveryBudget(
            remaining_planning_calls=max(0, self._limit("planning") - self.used("planning")),
            remaining_review_calls=max(0, self._limit("review") - self.used("review")),
            remaining_renders=max(0, self._limit("render") - self.used("render")),
            remaining_recovery_rounds=max(0, self._limit("recovery") - self.used("recovery")),
        )
