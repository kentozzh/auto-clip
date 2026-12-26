import asyncio
import importlib
from datetime import UTC, datetime, timedelta

import pytest


def test_role_switch_reaches_selected_factory(config_data, write_config, credentials):
    c = importlib.import_module("auto_clip.config")
    r = importlib.import_module("auto_clip.providers.registry")
    base = importlib.import_module("auto_clip.providers.base")
    seen = []
    events = []

    class MemoryRecorder:
        async def record(self, event):
            events.append(event)

    class RecordingBackend:
        async def generate(self, request, profile, context):
            assert request.role == context.role == "edit_planning"
            await context.recorder.record(
                base.CallEvent(
                    logical_call_id=context.logical_call_id,
                    attempt_no=1,
                    event_type="succeeded",
                    at=datetime.now(UTC),
                )
            )
            return base.CallResult[dict](
                data={"candidate_ids": ["one"]}, configured_model=profile.model
            )

    def factory(connection, profile):
        seen.append((connection.base_url, profile.model))
        return RecordingBackend()

    config_data["roles"]["edit_planning"] = "editor_fast"
    snapshot = c.freeze_config(
        c.load_config(
            write_config(config_data),
            {
                **credentials,
                "TEST_ALT_KEY": "test-alt-key",
            },
        )
    )
    registry = r.ProviderRegistry(snapshot, factories={"gemini": factory})
    profile = c.resolve_profile(snapshot, "edit_planning")
    backend = registry.resolve(profile, "edit_planning")
    request = base.ModelRequest(role="edit_planning", prompt="Select source intervals")
    context = base.CallContext(
        job_id="test-job",
        logical_call_id="test-planning-1",
        role="edit_planning",
        deadline_at=datetime.now(UTC) + timedelta(seconds=120),
        recorder=MemoryRecorder(),
    )
    result = asyncio.run(backend.generate(request, profile, context))
    assert result.configured_model == "gemini-3.5-flash-lite"
    assert result.data == {"candidate_ids": ["one"]}
    assert len(events) == 1 and events[0].logical_call_id == "test-planning-1"
    assert seen == [("https://gateway.example.test/gemini", "gemini-3.5-flash-lite")]


def test_bad_role_capability_fails_before_transport(config_data, write_config, credentials):
    c = importlib.import_module("auto_clip.config")
    r = importlib.import_module("auto_clip.providers.registry")
    snapshot = c.freeze_config(c.load_config(write_config(config_data), credentials))
    factory_calls = []
    registry = r.ProviderRegistry(
        snapshot, factories={"deepgram": lambda *a: factory_calls.append(a)}
    )
    with pytest.raises(c.ConfigError, match="roles.clip_review"):
        registry.resolve(c.resolve_profile(snapshot, "asr"), "clip_review")
    assert factory_calls == []


def test_explicit_empty_registry_reports_adapter_not_installed(
    config_data, write_config, credentials
):
    c = importlib.import_module("auto_clip.config")
    r = importlib.import_module("auto_clip.providers.registry")
    snapshot = c.freeze_config(c.load_config(write_config(config_data), credentials))
    with pytest.raises(r.AdapterNotInstalledError):
        r.ProviderRegistry(snapshot, factories={}).resolve(
            c.resolve_profile(snapshot, "asr"), "asr"
        )


def test_model_request_has_no_conversation_history():
    base = importlib.import_module("auto_clip.providers.base")
    with pytest.raises(ValueError):
        base.ModelRequest(role="clip_review", prompt="check", history=[{"secret_plot": "x"}])
    result = base.CallResult[dict](data={"pass": True}, configured_model="example")
    assert result.reported_model_version == "unknown"


def test_builtin_adapters_share_selected_connection_and_close(
    config_data, write_config, credentials, monkeypatch
):
    import socket

    c = importlib.import_module("auto_clip.config")
    r = importlib.import_module("auto_clip.providers.registry")

    def network_forbidden(*args, **kwargs):
        pytest.fail("Resolving an adapter must not make network requests")

    monkeypatch.setattr(socket.socket, "connect", network_forbidden)
    snapshot = c.freeze_config(c.load_config(write_config(config_data), credentials))
    registry = r.ProviderRegistry(snapshot)
    asr = registry.resolve(c.resolve_profile(snapshot, "asr"), "asr")
    planning = registry.resolve(c.resolve_profile(snapshot, "edit_planning"), "edit_planning")
    review = registry.resolve(c.resolve_profile(snapshot, "clip_review"), "clip_review")
    assert type(asr).__name__ == "DeepgramBackend"
    assert type(planning).__name__ == "GeminiBackend"
    assert planning is review  # A connection shares its transport/semaphore across roles.
    assert asr.http.connection == snapshot.config.providers["speech"]
    assert planning.http.connection == snapshot.config.providers["vision"]
    # Windows creates a local socketpair when opening an asyncio event loop.
    monkeypatch.undo()
    asyncio.run(registry.aclose())


def test_overlapping_jobs_share_registry_until_last_user_exits(config_data, write_config, credentials):
    from unittest.mock import AsyncMock, Mock

    from auto_clip.config import freeze_config, load_config
    from auto_clip.providers.registry import ProviderRegistryPool

    snapshot = freeze_config(load_config(write_config(config_data), credentials))
    backend = Mock(aclose=AsyncMock())
    factory = Mock(return_value=backend)
    pool = ProviderRegistryPool(factory)

    async def scenario():
        async with pool.use(snapshot) as first:
            with pytest.raises(asyncio.CancelledError):
                async with pool.use(snapshot) as second:
                    assert second is first
                    raise asyncio.CancelledError
            backend.aclose.assert_not_awaited()
        backend.aclose.assert_awaited_once()
        factory.assert_called_once_with(snapshot)
        async with pool.use(snapshot):
            assert factory.call_count == 2

    asyncio.run(scenario())
