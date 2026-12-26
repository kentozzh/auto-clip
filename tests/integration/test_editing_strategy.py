"""Per-submission editing strategy across the web service and persistent queue."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from auto_clip.api import create_app
from auto_clip.jobs.cache import output_perception_key, output_planning_key
from auto_clip.jobs.store import JobStore
from auto_clip.providers.registry import ProviderRegistryPool
from tests.integration.test_bundle_job import snapshot, uploads
from tests.integration.test_url_import import excel


@pytest.fixture
def service(tmp_path, config_data, write_config, credentials):
    base = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path / "store")
    return TestClient(create_app(
        store, snapshot_loader=lambda: base,
    )), store, base


def local_input(count):
    episodes = [
        {"episode_id": f"ep-{n + 1}", "episode_index": n + 1, "file_index": n}
        for n in range(count)
    ]
    files = [("files", (f"{n}.mp4", f"video-{n}".encode())) for n in range(count)]
    return {"metadata": json.dumps({"episodes": episodes})}, files


def test_strategy_choices_match_workbench(service):
    client, _, _ = service
    choices = client.get("/api/editing-strategies").json()
    assert choices["default"] == "original"
    assert [(o["value"], o["experimental"]) for o in choices["options"]] == [
        ("original", False), ("enhanced", True),
    ]
    assert [o["pipeline"] for o in choices["options"]] == ["output-first-1", "enhanced-1"]
    assert all(o["available"] for o in choices["options"])
    assert choices["options"][1]["max_extra_model_calls_per_window"] == 1
    page = client.get("/").text
    for option in choices["options"]:
        assert f'value="{option["value"]}"' in page
        assert option["label"] in page
    assert choices["options"][1]["description"] in page
    assert "{{" not in page


@pytest.mark.parametrize(("path", "key", "size"), [
    ("/jobs", "job_id", 1), ("/batches", "batch_id", 6),
])
def test_selection_is_frozen_per_submission_and_preserves_reuse(service, path, key, size):
    client, store, base = service
    data, files = local_input(4)

    def submit(**fields):
        result = client.post(path, data={**data, **fields}, files=files)
        assert result.status_code == 202, result.text
        return result.json()[key]

    original = submit()
    fields = {"editing_strategy": "enhanced", "strategy_version": "enhanced-1"}
    enhanced = submit(**fields)
    assert original != enhanced
    assert submit(**fields) == enhanced
    assert submit(editing_strategy="original") == submit() == original
    assert client.get(f"{path}/{original}").json()["editing_strategy"] == "original"
    assert client.get(f"{path}/{enhanced}").json()["editing_strategy"] == "enhanced"
    assert client.get(f"{path}/{enhanced}").json()["pipeline"] == "enhanced-1"
    jobs = JobStore(store.root).list_jobs()
    assert len(jobs) == size * 2
    assert "editing_strategy" not in base.model_dump_json()
    for job in jobs:
        if (job.batch_id or job.job_id) == original:
            assert job.snapshot == base
            assert job.pipeline == "output-first-1"
        else:
            assert (job.batch_id or job.job_id) == enhanced
            assert job.editing_strategy == "enhanced"
            assert job.pipeline == "enhanced-1"
            assert job.snapshot.sha256 != base.sha256


def test_strategy_separates_planning_but_shares_provider_limits(service):
    _, _, base = service
    other = base.with_editing_strategy("enhanced")
    assert other.with_editing_strategy("original") == base
    assert output_perception_key("source", base) == output_perception_key("source", other)
    for revision in (None, "job-1"):
        assert output_planning_key("bundle", (), base, recovery_job_id=revision) != (
            output_planning_key("bundle", (), other, recovery_job_id=revision)
        )

    async def overlap():
        pool = ProviderRegistryPool()
        async with pool.use(other) as first, pool.use(base) as second:
            assert first is second

    asyncio.run(overlap())


def test_url_and_excel_freeze_strategy_for_all_series(service, monkeypatch):
    client, store, _ = service
    urls = ["https://media.example/1", "https://media.example/2"]
    calls = []

    def download(urls, first_index, limit, *, title):
        calls.append(title)
        return uploads(str(title).encode(), b"second")

    monkeypatch.setattr("auto_clip.api.url_uploads", download)
    fields = {"editing_strategy": "enhanced", "strategy_version": "enhanced-1"}
    direct = client.post("/batches/urls", json={"urls": urls, **fields})
    assert direct.status_code == 202, direct.text
    files = excel([(title, i, url) for title in ["甲", "乙"] for i, url in enumerate(urls, 1)])
    preview = client.post("/batches/xlsx", files=files, data={**fields, "preview": "true"})
    assert preview.status_code == 200 and calls == [None]
    result = client.post("/batches/xlsx", files=files, data=fields)
    assert result.status_code == 202, result.text
    assert calls == [None, "甲", "乙"]
    jobs = store.list_jobs()
    assert len(jobs) == 3 and all(job.editing_strategy == "enhanced" for job in jobs)
    assert all(job.pipeline == "enhanced-1" for job in jobs)


def test_unknown_strategy_rejected_before_download_or_enqueue(service, monkeypatch):
    client, store, _ = service
    monkeypatch.setattr("auto_clip.api.url_uploads", lambda *a, **kw: pytest.fail("download"))
    invalid = {"editing_strategy": "typo"}
    data, files = local_input(2)
    for path in ("/jobs", "/batches"):
        assert client.post(path, files=files, data={**data, **invalid}).status_code == 422
    urls = ["https://media.example/a?sig=private", "https://media.example/b"]
    result = client.post("/batches/urls", json={"urls": urls, **invalid})
    assert result.status_code == 422 and "private" not in result.text
    sheet = excel([("甲", i, url) for i, url in enumerate(urls, 1)])
    assert client.post("/batches/xlsx", files=sheet, data=invalid).status_code == 422
    assert not store.list_jobs()


@pytest.mark.parametrize("fields", [
    {"editing_strategy": "enhanced"},
    {"editing_strategy": "enhanced", "strategy_version": "output-first-1"},
    {"editing_strategy": "enhanced", "strategy_version": "enhanced-2"},
    {"strategy_version": "enhanced-1"},
])
def test_incompatible_strategy_rejected_before_download_or_enqueue(service, monkeypatch, fields):
    client, store, _ = service
    monkeypatch.setattr("auto_clip.api.url_uploads", lambda *a, **kw: pytest.fail("download"))
    data, files = local_input(2)
    for path in ("/jobs", "/batches"):
        assert client.post(path, files=files, data={**data, **fields}).status_code == 409
    urls = ["https://media.example/a?sig=private", "https://media.example/b"]
    result = client.post("/batches/urls", json={"urls": urls, **fields})
    assert result.status_code == 409 and "private" not in result.text
    sheet = excel([("甲", i, url) for i, url in enumerate(urls, 1)])
    assert client.post("/batches/xlsx", files=sheet, data=fields).status_code == 409
    assert not store.list_jobs()


def test_service_can_disable_new_submissions_without_disabling_original(service):
    _, store, base = service
    client = TestClient(create_app(store, snapshot_loader=lambda: base, enhanced_available=False))
    strategies = client.get("/api/editing-strategies").json()["options"]
    assert [o["available"] for o in strategies] == [True, False]
    data, files = local_input(2)
    fields = {"editing_strategy": "enhanced", "strategy_version": "enhanced-1"}
    assert client.post("/jobs", files=files, data={**data, **fields}).status_code == 503
    assert not store.list_jobs()
    assert client.post("/jobs", files=files, data=data).status_code == 202


@pytest.mark.parametrize(("path", "key"), [("/jobs", "job_id"), ("/batches", "batch_id")])
def test_prompt_experiment_does_not_match_new_pipeline(service, path, key):
    client, store, base = service
    data, files = local_input(2)
    old_save = store.submit_series if path == "/batches" else store.submit_uploads
    old_id = old_save(uploads(b"video-0", b"video-1"), base.with_editing_strategy("enhanced"))
    fields = {"editing_strategy": "enhanced", "strategy_version": "enhanced-1"}
    new_id = client.post(path, data={**data, **fields}, files=files).json()[key]
    assert old_id != new_id
    jobs = store.list_jobs()
    assert len(jobs) == 2 and jobs[0].bundle.bundle_hash == jobs[1].bundle.bundle_hash
    assert jobs[0].snapshot == jobs[1].snapshot
    assert {j.pipeline for j in jobs} == {"output-first-1", "enhanced-1"}
    assert client.get(f"{path}/{old_id}").json()["pipeline"] == "output-first-1"
    entry = client.get(f"{path}/{new_id}").json()
    assert entry["pipeline"] == "enhanced-1"
    history = client.get("/api/history").json()["jobs"]
    assert {item["pipeline"] for item in history} == {"output-first-1", "enhanced-1"}
    if path == "/batches":
        assert entry["jobs"][0]["pipeline"] == "enhanced-1"
        batches = client.get("/api/batches").json()["batches"]
        assert {item["pipeline"] for item in batches} == {"output-first-1", "enhanced-1"}
