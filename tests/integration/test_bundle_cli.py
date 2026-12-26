"""CLI entry points for serving and processing persisted v2 jobs."""

import asyncio
import os
import socket
import subprocess
import sys
import time

import httpx

from tests.integration.test_bundle_job import snapshot, uploads


def test_worker_once_processes_queued_job_and_reports_input_failure(
    tmp_path, config_data, write_config, credentials, capsys
):
    from auto_clip.cli import main
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    job_id = store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials))
    waiting = store.submit_uploads(uploads(), store.get(job_id).snapshot, force=True)
    assert main(["worker", "--data-dir", str(tmp_path), "--once"]) == 0
    assert store.get(waiting).status == "queued"
    assert store.get(job_id).status == "rejected_input"
    assert job_id in capsys.readouterr().out


def test_worker_once_returns_when_existing_lease_is_busy(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.cli import main
    from auto_clip.jobs.store import JobStore

    store = JobStore(tmp_path)
    store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials))
    assert store.claim("another-worker") is not None
    assert main(["worker", "--data-dir", str(tmp_path), "--once"]) == 0


def test_worker_runs_two_jobs_in_one_batch_and_releases_capacity(
    tmp_path, config_data, write_config, credentials, monkeypatch
):
    from fastapi.testclient import TestClient

    from auto_clip.api import create_app
    from auto_clip.cli import _work_queue
    from auto_clip.jobs import runner
    from auto_clip.jobs.store import JobStore
    from tests.integration.test_series_batch import _submit

    store = JobStore(tmp_path)
    snap = snapshot(config_data, write_config, credentials)
    _submit(TestClient(create_app(store, snapshot_loader=lambda: snap)), 3)
    jobs = store.pending_job_ids()

    async def exercise():
        entered = asyncio.Queue()
        release = asyncio.Event()

        async def process(job_id, store, *, lease, registry_pool):
            await entered.put(job_id)
            await release.wait()
            store.finish_failure(lease, "no_suitable_clip", "test")
            return store.get(job_id)

        monkeypatch.setattr(runner, "run_job", process)
        worker = asyncio.create_task(_work_queue(store, poll_seconds=0.01))
        try:
            assert await asyncio.wait_for(entered.get(), 3) == jobs[0]
            assert await asyncio.wait_for(entered.get(), 3) == jobs[1]
            assert store.get(jobs[2]).status == "queued"
            release.set()
            assert await asyncio.wait_for(entered.get(), 3) == jobs[2]
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(exercise())


def test_web_serves_page_and_processes_queued_job(tmp_path, config_data, write_config, credentials):
    from auto_clip.jobs.store import JobStore

    data_dir = tmp_path / "data"
    store = JobStore(data_dir)
    job_id = store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    # Simulate Ctrl+C inside the child without signaling the test runner's console group.
    child = (
        "import _thread, sys, threading; from auto_clip.cli import main; "
        "threading.Thread(target=lambda: (sys.stdin.readline(), _thread.interrupt_main()), "
        "daemon=True).start(); raise SystemExit(main())"
    )
    with subprocess.Popen(
        [sys.executable, "-B", "-c", child, "web", "--port", str(port),
         "--config", str(tmp_path / "config.yaml"), "--data-dir", str(data_dir)],
        env={**os.environ, **credentials}, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    ) as process:
        try:
            root = f"http://127.0.0.1:{port}"
            with httpx.Client(trust_env=False, timeout=1) as client:
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        page = client.get(root)
                        job = client.get(f"{root}/jobs/{job_id}")
                    except httpx.TransportError:
                        pass
                    else:
                        assert page.status_code == 200
                        assert "Auto Clip" in page.text
                        job.raise_for_status()
                        if job.json()["status"] == "rejected_input":
                            break
                    time.sleep(0.1)
                else:
                    raise AssertionError("web did not serve the UI and process the queued job")
            output, _ = process.communicate(input="stop\n", timeout=10)
            assert process.returncode == 0, output
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.returncode != 0 and not process.stdout.closed:
                print(process.stdout.read())


def test_web_preflights_config_before_creating_data_directory(tmp_path, capsys):
    from auto_clip.cli import main

    data_dir = tmp_path / "data"
    assert main(["web", "--config", str(tmp_path / "missing.yaml"),
                 "--data-dir", str(data_dir)]) == 2
    assert "configuration_invalid:" in capsys.readouterr().err
    assert not data_dir.exists()


def test_web_does_not_claim_jobs_when_port_is_busy(tmp_path, config_data, write_config, credentials):
    from auto_clip.jobs.store import JobStore

    data_dir = tmp_path / "data"
    store = JobStore(data_dir)
    job_id = store.submit_uploads(uploads(), snapshot(config_data, write_config, credentials))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        result = subprocess.run(
            [sys.executable, "-B", "-m", "auto_clip", "web", "--port", str(port),
             "--config", str(tmp_path / "config.yaml"), "--data-dir", str(data_dir)],
            env={**os.environ, **credentials}, capture_output=True, check=False, timeout=15,
        )
    assert result.returncode != 0
    assert b"Uvicorn running" not in result.stderr
    assert str(port).encode() in result.stderr
    assert store.get(job_id).status == "queued"
