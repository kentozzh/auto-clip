import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event, Lock

import pytest
from fastapi.testclient import TestClient

from auto_clip.api import create_app
from auto_clip.config import freeze_config, load_config
from auto_clip.jobs.runner import run_job
from auto_clip.jobs.store import JobStore
from auto_clip.providers.base import CallResult, ProviderError
from auto_clip.providers.registry import ProviderRegistry
from tests.fixtures.build_media import build_media
from tests.integration.test_bundle_job import snapshot, uploads


def _visual_plan(episodes, durations):
    segments = []
    for episode, duration in zip(episodes, durations, strict=True):
        evidence = episode["observations"]
        first = next(note for note in evidence if note["start_ms"] == 0)
        last = next(note for note in evidence if note["end_ms"] == duration)
        segments.append({"first": first["evidence_id"], "last": last["evidence_id"]})
    return {"segments": segments}


def test_failed_submission_is_retryable_without_the_force_checkbox(
    tmp_path,
    config_data,
    write_config,
    credentials,
):
    store = JobStore(tmp_path)
    config = snapshot(config_data, write_config, credentials)
    first = store.submit_uploads(uploads(), config)
    store.finish_failure(store.claim("worker"), "processing_failed", "first attempt failed")
    second = store.submit_uploads(uploads(), config)
    assert second != first
    assert store.submit_uploads(uploads(), config) == second


@pytest.mark.parametrize("legacy_checkpoint", [False, True])
def test_rejected_job_reports_duration_limit_without_media_tool_details(
    tmp_path, config_data, write_config, credentials, monkeypatch, legacy_checkpoint,
):
    from auto_clip.jobs import output_first
    from auto_clip.media.timeline import MediaError

    config = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path / "store")
    source = build_media(tmp_path / "long.mov", duration=1201, fps=1, audio=False)
    started = datetime.now(UTC) - timedelta(seconds=5)
    job_id = store.submit_uploads(uploads(source.read_bytes()), config, now=started)
    if legacy_checkpoint:
        lease = store.claim("previous", now=started, lease_seconds=1)
        store.checkpoint(lease, "perception", "ep-1", {
            "excluded": "input_invalid",
            "detail": "Decoded presentation duration must be 0–300 seconds",
        }, now=started)

    perceive = output_first.perceive_output_episode

    async def perceive_or_fail(item, *args, **kwargs):
        if item.episode_index == 2:
            raise MediaError("media_failed", "ffprobe failed reading private/source.mp4")
        assert not legacy_checkpoint, "Saved exclusion should be reused"
        return await perceive(item, *args, **kwargs)

    monkeypatch.setattr(output_first, "perceive_output_episode", perceive_or_fail)
    job = asyncio.run(run_job(job_id, store))
    assert job.status == "rejected_input"
    assert "ep-1: input_invalid" in job.reason
    assert "300 s" in job.reason
    if not legacy_checkpoint:
        assert "1201.000 s" in job.reason
    assert "ep-2: media_failed" in job.reason
    assert "private/source" not in job.reason


def test_new_job_checks_duration_again_with_its_own_limit(
    tmp_path, config_data, write_config, credentials,
):
    store = JobStore(tmp_path / "store")
    source = build_media(tmp_path / "long.mov", duration=324, fps=1, audio=False).read_bytes()
    config_data["execution"] = {"max_source_duration_s": 600}
    wide = snapshot(config_data, write_config, credentials)
    wide_job = store.submit_uploads(uploads(source), wide)
    calls = []

    class Backend:
        async def generate(self, request, profile, context):
            calls.append(request.role)
            return CallResult(data={"observations": [
                {"start_ms": 0, "end_ms": 1000, "description": "The door opens."},
            ]}, configured_model=profile.model)

    def registry(snap):
        return ProviderRegistry(snap, factories={"gemini": lambda *_: Backend()})

    asyncio.run(run_job(wide_job, store, registry_factory=registry))
    checkpoint = store.get_checkpoint(wide_job, "perception", "ep-1")
    assert not checkpoint["cache_hit"] and "excluded" not in checkpoint

    config_data["execution"]["max_source_duration_s"] = 300
    strict = snapshot(config_data, write_config, credentials)
    job_id = store.submit_uploads(uploads(source), strict)
    job = asyncio.run(run_job(job_id, store, registry_factory=registry))
    assert job.status == "rejected_input"
    assert "ep-1: input_invalid" in job.reason and "300 s" in job.reason
    assert not store.get_checkpoint(job_id, "perception", "ep-1")["cache_hit"]
    assert calls == ["episode_understanding"]


@pytest.mark.parametrize(
    ("initial_ms", "revision_ms", "expected_ms", "expected_calls", "strategy"),
    [(79000, 138000, 138000, 2, "original"), (79000, 74000, 79000, 2, "original"),
     (79000, None, 79000, 2, "original"), (128000, None, 128000, 1, "original"),
     (79000, 138000, 138000, 2, "enhanced")],
)
def test_duration_revision_keeps_the_best_renderable_plan(
    tmp_path, config_data, write_config, credentials,
    initial_ms, revision_ms, expected_ms, expected_calls, strategy,
):
    config_data["config_version"] = 2
    config_data["providers"]["vision"]["max_retries"] = 0
    config = freeze_config(load_config(write_config(config_data), credentials))
    config = config.with_editing_strategy(strategy)
    store = JobStore(tmp_path / "store")
    files = [
        build_media(tmp_path / f"ep-{i}.mov", duration=75 + i, audio=False, fps=5)
        for i in (1, 2)
    ]
    job_id = store.submit_uploads(uploads(*(path.read_bytes() for path in files)), config)
    planning_calls = []
    planning_payloads = []
    prompts = []

    class Backend:
        async def generate(self, request, profile, context):
            if request.role == "episode_understanding":
                result = {"observations": [
                    {"start_ms": 0, "end_ms": 3000, "description": "A conflict develops."},
                    *({"start_ms": end - 1000, "end_ms": end, "description": "A turning point."}
                      for end in (34000, 39000, 40000, 58000, 68000, 70000)),
                ]}
            else:
                planning_calls.append(context.logical_call_id)
                planning_payloads.append(request.payload)
                prompts.append(request.prompt)
                duration_ms = initial_ms
                if context.logical_call_id == "plan:2":
                    revision = request.payload["duration_revision"]
                    assert revision["measured_duration_ms"] == 79000
                    assert revision["missing_ms"] == 41000
                    assert revision["segments"] == [
                        ["ep-1", 0, 40000], ["ep-2", 0, 39000],
                    ]
                    if revision_ms is None:
                        raise ProviderError("Temporary planner failure", stage=request.role)
                    duration_ms = revision_ms
                first = 40000 if duration_ms < 120000 else 70000
                result = {"candidates": [_visual_plan(
                    request.payload["episodes"], [first, duration_ms - first],
                )]}
            return CallResult(data=result, configured_model=profile.model)

    job = asyncio.run(run_job(
        job_id, store,
        registry_factory=lambda snap: ProviderRegistry(snap, factories={"gemini": lambda *_: Backend()}),
    ))
    assert job.status == "succeeded", job.reason
    assert job.manifest["actual_duration_ms"] == expected_ms
    assert planning_calls == [f"plan:{index}" for index in range(1, expected_calls + 1)]
    root = Path(__file__).resolve().parents[2]
    original = (root / "src/auto_clip/prompts/plan_output_first.md").read_text(encoding="utf-8")
    variant = (root / "src/auto_clip/prompts/edit_variant.md").read_text(encoding="utf-8")
    assert prompts[0] == (original + "\n" + variant if strategy == "enhanced" else original)
    assert prompts[1:] == [original] * (expected_calls - 1)
    assert planning_payloads[0]["preferred_duration_ms"] == (135000, 165000)
    assert "duration_revision" not in planning_payloads[0]
    assert store.budget_used(job_id, "recovery") == expected_calls - 1


def test_legacy_task_never_satisfies_new_strategy_deduplication(
    tmp_path,
    config_data,
    write_config,
    credentials,
):
    store = JobStore(tmp_path)
    config = snapshot(config_data, write_config, credentials)
    old = store.submit_uploads(uploads(), config)
    with store._db() as db:
        db.execute("UPDATE jobs SET pipeline='legacy' WHERE job_id=?", (old,))
    current = store.submit_uploads(uploads(), config)
    assert current != old
    assert store.get(old).status == "queued"
    assert store.submit_uploads(uploads(), config) == current


def test_render_rejects_unverified_story_before_cache_lookup():
    from unittest.mock import Mock

    from auto_clip.jobs.output_first import _render
    from auto_clip.media.timeline import MediaError

    cache = Mock()
    plan = Mock(story=None)

    def render():
        return asyncio.run(_render(
            job=None, lease=None, store=None, cache=cache, budget=None, selected=plan,
            media=None, policy=None, work=None, attempt=1, deadline=None,
        ))

    with pytest.raises(MediaError, match="no verified story"):
        render()
    plan.story = Mock()
    plan.story.coverage.side_effect = ValueError("Model evidence falls outside the render map")
    with pytest.raises(ValueError, match="outside the render map"):
        render()
    cache.get.assert_not_called()


@pytest.mark.parametrize("repair_story", ["rewrite", "invalid", "select", "decline", "unknown", "ignores_menu"])
def test_flash_schema_rejections_and_story_validation_are_recorded(
    tmp_path, local_bailian_data, write_config, repair_story
):
    import httpx

    from auto_clip.providers.bailian import BailianBackend
    from auto_clip.providers.http import ProviderHTTP

    local_bailian_data["profiles"]["understand"]["model"] = "qwen3.7-flash"
    env = {"TEST_BAILIAN_KEY": "offline-test"}
    config = freeze_config(load_config(write_config(local_bailian_data), env))
    store = JobStore(tmp_path / "store")
    paths = [build_media(tmp_path / f"ep-{i}.mov", duration=4 + i, audio=False) for i in (1, 2)]
    job_id = store.submit_uploads(uploads(*(path.read_bytes() for path in paths)), config)
    valid = {"start_ms": 0, "end_ms": 3000, "description": "A character opens the door."}
    observations = [
        valid,
        {"start_ms": 0, "description": "Private text"},
        valid | {"start_ms": "1.5"},
        valid | {"start_ms": 3000},
        valid | {"end_ms": 9000},
        valid | {"description": "  "},
        valid | {"private-field-name": "Private text"},
        "Private text",
        valid | {"description": 42},
    ]
    schemas, planning_requests = [], []

    async def handler(request):
        body = json.loads(request.content)
        parts = body["messages"][0]["content"]
        schema, evidence = parts[-1]["text"].split("JSON Schema:\n", 1)[1].split(
            "\nInput evidence:\n", 1
        )
        if body["model"] == "qwen3.7-flash":
            schemas.append(json.loads(schema)["properties"]["observations"])
            result = {"observations": observations}
        else:
            payload = json.loads(evidence)
            episodes = payload["episodes"]
            assert [episode["observations"] for episode in episodes] == [
                [valid | {"evidence_id": "ep-1:v1"}], [valid | {"evidence_id": "ep-2:v1"}],
            ]
            planning_requests.append(payload)
            candidate = _visual_plan(episodes, [3000, 3000])
            if repair_story in {"select", "decline", "unknown", "ignores_menu"}:
                if len(planning_requests) == 1:
                    candidate["segments"].reverse()
                else:
                    options = payload["repair_options"]
                    assert options and options[0]["duration_ms"] == 6000
                    assert options[0]["segments"] == candidate["segments"]
                    item = json.loads(schema)["properties"]["candidates"]["items"]
                    assert item["required"] == ["repair_id"] and item["additionalProperties"] is False
                    assert item["properties"]["repair_id"]["enum"] == [o["repair_id"] for o in options]
                    if repair_story != "ignores_menu":
                        candidate = {"repair_id": options[0]["repair_id"] if repair_story == "select" else "unknown"}
            elif len(planning_requests) == 1 or repair_story == "invalid":
                candidate["segments"][0]["last"] = "ep-2:v1"
            result = {"candidates": [] if repair_story == "decline" and len(planning_requests) == 2 else [candidate]}
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}],
        })

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            def registry(snap):
                return ProviderRegistry(snap, factories={
                    "bailian": lambda connection, _: BailianBackend(
                        connection, http=ProviderHTTP(connection, client=client, env=env)
                    ),
                })
            return await run_job(job_id, store, registry_factory=registry)

    job = asyncio.run(run())
    assert len(schemas) == 2
    for schema in schemas:
        item = schema["items"]
        assert item["type"] == "object"
        assert set(item["required"]) == {"start_ms", "end_ms", "description"}
        assert {key: value["type"] for key, value in item["properties"].items()} == {
            "start_ms": "integer", "end_ms": "integer", "description": "string",
        }
    assert len(planning_requests) == 2
    first_attempt = store.get_checkpoint(job_id, "planning", "direct:1")
    assert first_attempt["raw_candidates"]
    expected = "must be from one episode" if repair_story in {"rewrite", "invalid"} else "out of order"
    assert expected in first_attempt["rejected"][0]
    if repair_story in {"rewrite", "invalid"}:
        assert expected in planning_requests[1]["previous_contract_errors"][0]
    else:
        assert "previous_contract_errors" not in planning_requests[1]
    if repair_story in {"rewrite", "select"}:
        assert job.status == "succeeded", job.reason
    else:
        assert job.status == "no_suitable_clip", job.reason
        assert "candidate" in job.reason.lower()
        assert job.manifest is None
        assert store.budget_used(job_id, "render") == 0
    for episode_id in ("ep-1", "ep-2"):
        warnings = store.get_checkpoint(job_id, "perception", episode_id)["warnings"]
        assert warnings == [
            "Discarded 8 invalid observations",
            "observations[1]: end_ms is required",
            "observations[2]: start_ms must be an integer",
            "observations[3]: end_ms must be greater than start_ms",
            "observations[4]: end_ms exceeds video presentation end",
            "observations[5]: description must contain non-whitespace text",
            "observations[6]: unexpected field",
            "observations[7]: observation must be an object",
            "observations[8]: description must be a string",
        ]


def test_media_prepares_later_episodes_while_vision_slot_is_busy(
    tmp_path, config_data, write_config, credentials, monkeypatch
):
    from auto_clip.media.prepare import prepare_media

    config_data["config_version"] = 2
    config_data["providers"]["vision"]["max_concurrency"] = 1
    config = freeze_config(load_config(write_config(config_data), credentials))
    store = JobStore(tmp_path / "store")
    paths = [build_media(tmp_path / f"ep-{i}.mov", duration=4 + i, audio=False) for i in (1, 2, 3)]
    prepared = set()
    prepared_lock = Lock()
    all_prepared = Event()
    vision_busy = False

    def capture_prepared(source, *args, **kwargs):
        media = prepare_media(source, *args, **kwargs)
        with prepared_lock:
            prepared.add(source)
            if len(prepared) == len(paths):
                all_prepared.set()
        return media

    monkeypatch.setattr("auto_clip.media.output_first.prepare_media", capture_prepared)

    class Backend:
        async def generate(self, request, profile, context):
            nonlocal vision_busy
            if request.role == "episode_understanding":
                assert not vision_busy, "Vision calls exceeded their own concurrency limit"
                vision_busy = True
                try:
                    assert await asyncio.to_thread(all_prepared.wait, 10), (
                        "Later episodes did not finish preparing while the vision slot was held"
                    )
                finally:
                    vision_busy = False
                data = {"observations": [
                    {"start_ms": 0, "end_ms": 4000, "description": "A character makes a choice."},
                ]}
            else:
                episodes = request.payload["episodes"]
                data = {"candidates": [_visual_plan(episodes, [4000] * len(episodes))]}
            return CallResult(data=data, configured_model=profile.model)

    with TestClient(create_app(store, snapshot_loader=lambda: config)) as client:
        response = client.post(
            "/jobs",
            data={"metadata": json.dumps({"episodes": [
                {"episode_id": f"ep-{i}", "episode_index": i, "file_index": i - 1}
                for i in (1, 2, 3)
            ]})},
            files=[("files", (path.name, path.read_bytes(), "video/quicktime")) for path in paths],
        )
    assert response.status_code == 202, response.text
    job = asyncio.run(run_job(
        response.json()["job_id"], store,
        registry_factory=lambda snap: ProviderRegistry(snap, factories={"gemini": lambda *_: Backend()}),
    ))
    assert job.status == "succeeded", job.reason


@pytest.mark.parametrize(
    ("blocked_index", "resume"), [(None, False), (2, False), (3, False), (2, True)]
)
def test_job_delivers_short_multiepisode_clip_without_separate_review_model(
    tmp_path,
    config_data,
    write_config,
    credentials,
    monkeypatch,
    blocked_index,
    resume,
):
    config_data["config_version"] = 2
    config_data["roles"].pop("clip_review")
    config_data["providers"]["vision"]["max_retries"] = 0
    config = freeze_config(load_config(write_config(config_data), credentials))
    root = tmp_path / "store"
    store = JobStore(root)
    client = TestClient(create_app(store, snapshot_loader=lambda: config))
    # Three distinct short files. An excluded middle source must leave the original order intact.
    indexes = (2, 3) if blocked_index == 3 else (1, 2, 3)
    paths = [build_media(tmp_path / f"ep-{i}.mov", duration=4 + i, audio=False) for i in indexes]

    def fail_optional_subtitles(*args, **kwargs):
        pytest.fail("MP4 delivery should not generate an external subtitle")

    monkeypatch.setattr("auto_clip.media.subtitles.write_subtitles", fail_optional_subtitles)

    class Backend:
        async def generate(self, request, profile, context):
            if request.role == "episode_understanding":
                if context.logical_call_id.startswith(f"ep-{blocked_index}:"):
                    raise ProviderError(
                        "blocked source",
                        code="content_filtered",
                        stage=request.role,
                        request_id="blocked-request-id",
                    )
                data = {
                    "observations": [
                        {"start_ms": 0, "end_ms": 1000000, "description": "outside source"},
                        {"start_ms": 0, "end_ms": 4000, "description": "A person makes a choice."},
                    ]
                }
            elif request.role == "edit_planning":
                episodes = request.payload["episodes"]
                assert all(len(item["observations"]) == 1 for item in episodes)
                data = {"candidates": [_visual_plan(episodes, [4000] * len(episodes))]}
            else:
                raise AssertionError(f"Unexpected model call: {request.role}")
            return CallResult(data=data, configured_model=profile.model)

    response = client.post(
        "/jobs",
        data={
            "metadata": json.dumps(
                {
                    "episodes": [
                        {
                            "episode_id": f"ep-{index}",
                            "episode_index": index,
                            "file_index": position,
                        }
                        for position, index in enumerate(indexes)
                    ]
                }
            )
        },
        files=[("files", (path.name, path.read_bytes(), "video/quicktime")) for path in paths],
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]

    def registry_factory(snap):
        return ProviderRegistry(snap, factories={"gemini": lambda *_: Backend()})

    if resume:
        import auto_clip.jobs.output_first as pipeline

        async def crash_before_planning(*args, **kwargs):
            raise RuntimeError("worker crashed after perception")

        with monkeypatch.context() as patch:
            patch.setattr(pipeline, "request_edits", crash_before_planning)
            with pytest.raises(RuntimeError, match="worker crashed after perception"):
                asyncio.run(run_job(job_id, store, registry_factory=registry_factory))
        with store._db() as db:
            expired = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
            db.execute("UPDATE jobs SET lease_until=? WHERE job_id=?", (expired, job_id))
            # A superseded local-plan checkpoint must not replace model planning on resume.
            store._write_checkpoint(db, job_id, "fallback", "local", {
                "plan": {"candidate_id": "local-fallback"}, "reasons": ["old planning failure"],
            })

    job = asyncio.run(run_job(job_id, store, registry_factory=registry_factory))
    if resume:
        assert store.get_checkpoint(job_id, "perception", "ep-1")["cache_hit"]
    entry, = client.get("/api/history").json()["jobs"]
    steps = entry["stages"]
    assert {step["episode_index"] for step in steps if step["stage"] == "prepare"} == set(indexes)
    if blocked_index is not None:
        excluded = store.get_checkpoint(job_id, "perception", f"ep-{blocked_index}")
        assert excluded["request_id"] == "blocked-request-id"
    if blocked_index == 3:
        assert job.status == "no_suitable_clip"
        assert "content_filtered" in job.reason
        return
    assert job.status == "succeeded", job.reason
    phases = {step["stage"]: step for step in steps}
    assert {
        "prepare", "validation", "planning", "render", "technical", "delivery"
    } <= phases.keys()
    assert "subtitle" not in phases
    assert phases["delivery"]["elapsed_ms"] >= 0
    status = client.get(f"/jobs/{job_id}").json()
    assert status["actual_duration_ms"] == (8000 if blocked_index else 12000)
    assert status["artifacts"] == ["clip.mp4", "manifest.json"]
    result = client.get(f"/jobs/{job_id}/artifacts/clip.mp4")
    assert result.status_code == 200
    assert result.content[4:8] == b"ftyp"
    assert job.manifest["used_episode_ids"] == (
        ["ep-1", "ep-3"]
        if blocked_index
        else [
            "ep-1",
            "ep-2",
            "ep-3",
        ]
    )
    assert Path(job.manifest["files"][0]["path"]).is_file()
