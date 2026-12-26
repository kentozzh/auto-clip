"""Commands for configuration, the web service, and job processing."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from auto_clip.config import (
    OUTPUT_FIRST_ROLES,
    V1_ROLES,
    ConfigError,
    freeze_config,
    load_config,
    resolve_profile,
)

if TYPE_CHECKING:
    import uvicorn

    from auto_clip.jobs.store import JobStore


async def _work_queue(store: JobStore, *, poll_seconds: float = 2.0, once: bool = False) -> None:
    from auto_clip.jobs.input_cleanup import reclaim_inputs
    from auto_clip.jobs.perception_cleanup import reclaim_perception
    from auto_clip.jobs.runner import run_job
    from auto_clip.jobs.subtitle_cleanup import reclaim_subtitles
    from auto_clip.providers.registry import ProviderRegistryPool

    pool = ProviderRegistryPool()
    loop = asyncio.get_running_loop()
    next_cleanup = loop.time() + 300
    active = set()
    try:
        while True:
            if loop.time() >= next_cleanup:
                await asyncio.to_thread(reclaim_inputs, store)
                await asyncio.to_thread(reclaim_perception, store)
                await asyncio.to_thread(reclaim_subtitles, store)
                next_cleanup = loop.time() + 300
            while lease := store.claim("worker"):
                task = asyncio.create_task(
                    run_job(lease.job_id, store, lease=lease, registry_pool=pool)
                )
                active.add(task)
                if once:
                    break
            if active:
                completed, pending = await asyncio.wait(
                    active, timeout=None if once else poll_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in completed:
                    result = task.result()
                    if result.status not in {"queued", "running"}:
                        print(f"{result.job_id}: {result.status}", flush=True)
                active = pending
            elif not once:
                await asyncio.sleep(poll_seconds)
            if once:
                return
    finally:
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)


async def _serve_with_worker(server: uvicorn.Server, store: JobStore) -> None:
    async def work_when_listening() -> None:
        try:
            while not server.started:
                await asyncio.sleep(0.05)
            if not server.should_exit:
                await _work_queue(store)
        finally:
            # If the worker fails, shut down the web service and surface the error.
            server.should_exit = True

    worker = asyncio.create_task(work_when_listening())
    try:
        await server.serve()
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="auto-clip")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-config", help="Validate config without contacting providers")
    check.add_argument("--config", type=Path, default=Path("config/local.yaml"))
    serve = commands.add_parser("serve", help="Start the internal bundle upload API")
    web = commands.add_parser("web", help="Start the web workspace and queue worker together")
    for server_command in (serve, web):
        server_command.add_argument("--config", type=Path, default=Path("config/local.yaml"))
        server_command.add_argument("--data-dir", type=Path, default=Path("data"))
        server_command.add_argument("--host", default="127.0.0.1")
        server_command.add_argument("--port", type=int, default=8000)
    worker = commands.add_parser("worker", help="Process queued bundle jobs")
    worker.add_argument("--data-dir", type=Path, default=Path("data"))
    worker.add_argument("--once", action="store_true")
    worker.add_argument("--poll-seconds", type=float, default=2.0)
    run = commands.add_parser("run-job", help="Process one persisted bundle job")
    run.add_argument("--data-dir", type=Path, default=Path("data"))
    run.add_argument("--job-id", required=True)
    export = commands.add_parser("export-finished", help="List verified videos still in the finished folder")
    export.add_argument("--data-dir", type=Path, default=Path("data"))
    deduplicate = commands.add_parser(
        "deduplicate-inputs", help="Verify and hard-link duplicate historical inputs"
    )
    deduplicate.add_argument("--data-dir", type=Path, default=Path("data"))
    pause = commands.add_parser("pause-batch", help="Pause unfinished jobs in a series batch")
    resume = commands.add_parser("resume-batch", help="Return a paused series batch to the queue")
    for batch_command in (pause, resume):
        batch_command.add_argument("--data-dir", type=Path, default=Path("data"))
        batch_command.add_argument("--batch-id", required=True)
    args = parser.parse_args(argv)
    if args.command == "deduplicate-inputs":
        from auto_clip.jobs.input_backfill import backfill_inputs, check_backfill_root
        from auto_clip.jobs.store import JobStore

        try:
            check_backfill_root(args.data_dir)
            result = backfill_inputs(JobStore(args.data_dir, reclaim_on_open=False))
        except (OSError, ValueError, sqlite3.Error) as error:
            print(f"Cannot deduplicate inputs: {error}", file=sys.stderr)
            return 1
        for issue in result.issues:
            print(issue, file=sys.stderr)
        print(json.dumps({
            "files": result.files, "linked": result.linked,
            "reclaimed_bytes": result.reclaimed_bytes, "issues": len(result.issues),
        }))
        return int(bool(result.issues))
    if args.command == "export-finished":
        from auto_clip.jobs.store import JobStore

        store = JobStore(args.data_dir)
        count = sum(1 for _ in store.export_finished())
        print(f"{count} MP4 -> {store.finished_root}")
        return 0
    if args.command in {"pause-batch", "resume-batch"}:
        from auto_clip.jobs.store import JobStore

        store = JobStore(args.data_dir)
        action = store.pause_batch if args.command == "pause-batch" else store.resume_batch
        try:
            changed = action(args.batch_id)
        except KeyError:
            print(f"Unknown batch: {args.batch_id}", file=sys.stderr)
            return 2
        print(f"{args.batch_id}: {changed} jobs updated")
        return 0
    if args.command in {"worker", "run-job"}:
        from auto_clip.jobs.store import JobStore

        store = JobStore(args.data_dir)
        if args.command == "run-job":
            from auto_clip.jobs.runner import run_job

            result = asyncio.run(run_job(args.job_id, store))
            print(f"{result.job_id}: {result.status}")
            return 0
        if args.poll_seconds <= 0:
            parser.error("--poll-seconds must be positive")
        asyncio.run(_work_queue(store, poll_seconds=args.poll_seconds, once=args.once))
        return 0
    if args.command in {"serve", "web"}:
        if args.command == "web":
            try:
                load_config(args.config)
            except ConfigError as error:
                print(f"configuration_invalid: {error}", file=sys.stderr)
                return 2

        import uvicorn

        from auto_clip.api import create_app
        from auto_clip.jobs.store import JobStore

        store = JobStore(args.data_dir)
        app = create_app(store, config_path=args.config)
        if args.command == "serve":
            uvicorn.run(app, host=args.host, port=args.port)
        else:
            server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port))
            try:
                asyncio.run(_serve_with_worker(server, store))
            except KeyboardInterrupt:
                pass
        return 0
    try:
        snapshot = freeze_config(load_config(args.config))
    except ConfigError as error:
        print(f"configuration_invalid: {error}", file=sys.stderr)
        return 2
    print("Configuration valid (static preflight; providers not contacted).")
    for role in V1_ROLES if snapshot.config.config_version == 1 else OUTPUT_FIRST_ROLES:
        profile = resolve_profile(snapshot, role)
        print(f"{role}: {snapshot.config.roles[role]} -> {profile.provider} / {profile.model}")
    print(f"snapshot sha256: {snapshot.sha256}")
    return 0
