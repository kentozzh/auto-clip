"""Read recorded work and estimate listed API charges from reported usage."""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from sqlite3 import Connection, Row
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from auto_clip.config import ModelRole, ProviderConnection

if TYPE_CHECKING:
    from auto_clip.jobs.store import JobRecord

CALL_ROLES: dict[str, ModelRole] = {
    "asr": "asr",
    "understanding": "episode_understanding",
    "arc_linking": "arc_linking",
    "planning": "edit_planning",
    "enhancement": "edit_planning",
    "review": "clip_review",
}

_USAGE_FIELDS = (
    "input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens", "audio_seconds",
)
_TIMED_STAGES = {
    "prepare", "perception", "link", "planning", "validation", "render",
    "technical", "review", "subtitle", "delivery", "scene_analysis", "enhancement", "cut_review",
    "event_review",
}


def read_attempts(db: Connection, job_id: str) -> dict[tuple[str, str, int], dict]:
    attempts: dict[tuple[str, str, int], dict] = {}
    events = db.execute(
        "SELECT kind, logical_call_id, attempt_no, event_type, payload FROM call_events "
        "JOIN budget ON budget.job_id=call_events.job_id AND item_key=logical_call_id "
        "WHERE call_events.job_id=? AND phase IN ('generate','transcribe') "
        "AND event_type IN ('started','succeeded','failed') ORDER BY call_events.rowid",
        (job_id,),
    )
    for event in events:
        key = (event["kind"], event["logical_call_id"], event["attempt_no"])
        payload = json.loads(event["payload"])
        details = attempts.setdefault(key, {"timing_status": "incomplete"})
        if event["event_type"] != "started":
            details["timing_status"] = event["event_type"]
            # An adapter can reject the result after the HTTP response was timed.
            if payload.get("elapsed_ms") is not None:
                details.setdefault("elapsed_ms", payload["elapsed_ms"])
        usage = payload.get("usage") or {}
        details.update({field: usage[field] for field in _USAGE_FIELDS if usage.get(field) is not None})
    return attempts


def read_stage_timings(db: Connection, job_id: str) -> list[dict]:
    stages = []
    for row in db.execute(
        "SELECT stage,item_key,payload FROM checkpoints WHERE job_id=? ORDER BY rowid", (job_id,)
    ):
        if row["stage"] not in _TIMED_STAGES:
            continue
        payload = json.loads(row["payload"])
        elapsed = payload.get("elapsed_ms")
        if type(elapsed) is int and elapsed >= 0:
            stages.append({
                "stage": row["stage"], "key": row["item_key"], "elapsed_ms": elapsed,
                "cache_hit": payload.get("cache_hit", False),
                "timing_status": payload.get("timing_status") or (
                    "failed" if payload.get("excluded") else None
                ),
            })
    return stages


def _estimate(connection: ProviderConnection, model: str, usage: dict) -> Decimal | None:
    if connection.type != "bailian":
        return None
    host = urlsplit(connection.base_url or "").hostname or ""
    if host != "dashscope.aliyuncs.com" and not host.endswith(".cn-beijing.maas.aliyuncs.com"):
        return None
    input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
    cached = usage.get("cached_input_tokens", 0)
    if input_tokens is None or output_tokens is None or cached > input_tokens:
        return None
    # Beijing published rates in hundredths of CNY per million tokens.
    if model == "qwen3.8-omni-flash":
        input_rate, cached_rate, output_rate = 80, 10, 270
    elif model == "qwen3.7-flash":
        if input_tokens <= 32_000:
            input_rate, cached_rate, output_rate = 20, 4, 80
        elif input_tokens <= 256_000:
            input_rate, cached_rate, output_rate = 60, 12, 240
        else:
            input_rate, cached_rate, output_rate = 120, 24, 480
    else:
        return None
    # Bailian already includes reasoning in completion_tokens.
    total = input_rate * (input_tokens - cached) + cached_rate * cached + output_rate * output_tokens
    return Decimal(total).scaleb(-8)


def _reported_sum(calls: list[dict], field: str) -> int | None:
    values = [call[field] for call in calls if call[field] is not None]
    return sum(values) if values else None


def _elapsed(start: datetime, end: datetime) -> int:
    return max(0, int((end - start).total_seconds() * 1000))


def build_history_entry(
    job: JobRecord, row: Row, attempts: dict[tuple[str, str, int], dict], stages: list[dict],
    now: datetime, download_url: str | None,
) -> dict:
    manifest = job.manifest or {}
    finished_at = row["finished_at"]
    elapsed = None
    if finished_at:
        elapsed = _elapsed(job.created_at, datetime.fromisoformat(finished_at))
    elif job.status in {"queued", "running", "paused"}:
        elapsed = _elapsed(job.created_at, now)
    elif job.status == "succeeded":
        elapsed = manifest.get("statistics", {}).get("elapsed_ms") or None
    started_at = row["first_started_at"]
    queue_wait = (
        _elapsed(job.created_at, datetime.fromisoformat(started_at)) if started_at else elapsed
    )
    processing = None
    if started_at and elapsed is not None and queue_wait is not None:
        paused_ms = row["paused_processing_ms"]
        if row["paused_at"]:
            paused_ms += _elapsed(datetime.fromisoformat(row["paused_at"]), now)
        processing = max(0, elapsed - queue_wait - paused_ms)

    calls = []
    episode_indices = {episode.episode_id: episode.episode_index for episode in job.bundle.episodes}
    costs = []
    unpriced = api_calls = 0
    config = job.snapshot.config
    for (kind, call_id, attempt_no), usage in attempts.items():
        role = CALL_ROLES.get(kind)
        if role is None or role not in config.roles:
            continue
        profile = config.profiles[config.roles[role]]
        connection = config.providers[profile.provider]
        local = connection.type == "faster_whisper"
        cost = None if local else _estimate(connection, profile.model, usage)
        if not local:
            api_calls += 1
            if cost is None:
                unpriced += 1
            else:
                costs.append(cost)
        calls.append({
            "role": role, "logical_call_id": call_id, "attempt_no": attempt_no,
            "provider": connection.type, "model": profile.model,
            "episode_index": episode_indices.get(call_id.rpartition(":")[0]),
            "elapsed_ms": usage.get("elapsed_ms"),
            "timing_status": usage["timing_status"],
            **{field: usage.get(field) for field in _USAGE_FIELDS},
            "estimated_cost_cny": format(cost.normalize(), "f") if cost is not None else None,
        })

    known_cost = sum(costs, Decimal(0)) if costs or not api_calls else None
    return {
        "job_id": job.job_id,
        "pipeline": job.pipeline,
        "editing_strategy": job.editing_strategy,
        "status": job.status,
        "current_stage": job.current_stage,
        "reason": job.reason,
        "created_at": row["created_at"],
        "finished_at": finished_at,
        "elapsed_ms": elapsed,
        "queue_wait_ms": queue_wait,
        "processing_ms": processing,
        "episodes": [episode.asset.original_name for episode in job.bundle.episodes],
        "download_url": download_url,
        "usage": {
            "api_calls": api_calls,
            "input_tokens": _reported_sum(calls, "input_tokens"),
            "output_tokens": _reported_sum(calls, "output_tokens"),
            "estimated_cost_cny": format(known_cost.normalize(), "f")
            if known_cost is not None else None,
            "unpriced_calls": unpriced,
        },
        "calls": calls,
        "stages": [
            {**step, "episode_index": episode_indices.get(step["key"])
             if step["stage"] in {"prepare", "perception"} else None}
            for step in stages
        ],
    }
