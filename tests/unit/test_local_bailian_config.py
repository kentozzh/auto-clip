import asyncio
from copy import deepcopy

import pytest

from auto_clip.config import (
    ConfigError,
    ConfigSnapshot,
    freeze_config,
    load_config,
    resolve_profile,
)


def test_local_connection_needs_no_key_and_cloud_profiles_are_independent(
    local_bailian_data,
    write_config,
):
    snap = freeze_config(load_config(write_config(local_bailian_data), {"TEST_BAILIAN_KEY": "key"}))
    assert snap.config.providers["local"].api_key_env is None
    assert snap.config.providers["local"].base_url is None
    assert ConfigSnapshot.model_validate_json(snap.model_dump_json()) == snap
    changed = deepcopy(local_bailian_data)
    changed["profiles"]["review"]["options"] = {"max_output_tokens": 4096}
    other = freeze_config(load_config(write_config(changed), {"TEST_BAILIAN_KEY": "key"}))
    assert resolve_profile(snap, "edit_planning") == resolve_profile(other, "edit_planning")
    assert resolve_profile(snap, "clip_review") != resolve_profile(other, "clip_review")
    with pytest.raises(ConfigError, match="credential"):
        load_config(write_config(changed), {})


def test_cuda_is_explicit_and_changes_snapshot(local_bailian_data, write_config):
    first = freeze_config(
        load_config(write_config(local_bailian_data), {"TEST_BAILIAN_KEY": "key"})
    )
    local_bailian_data["profiles"]["speech"]["options"].update(
        device="cuda",
        compute_type="float16",
        device_index=1,
    )
    second = freeze_config(
        load_config(write_config(local_bailian_data), {"TEST_BAILIAN_KEY": "key"})
    )
    assert second.sha256 != first.sha256
    assert resolve_profile(second, "asr").options.device_index == 1


def test_budget_vision_profile_round_trips_without_changing_other_roles(
    local_bailian_data, write_config
):
    first = freeze_config(load_config(write_config(local_bailian_data), {"TEST_BAILIAN_KEY": "key"}))
    local_bailian_data["profiles"]["understand"]["model"] = "qwen3.7-flash"
    local_bailian_data["profiles"]["understand"]["options"] = {
        "video_fps": 0.8, "target_input_tokens": 24000,
    }
    budget = freeze_config(load_config(write_config(local_bailian_data), {"TEST_BAILIAN_KEY": "key"}))
    assert ConfigSnapshot.model_validate_json(budget.model_dump_json()) == budget
    assert resolve_profile(budget, "episode_understanding").options.video_fps == 0.8
    assert resolve_profile(budget, "edit_planning") == resolve_profile(first, "edit_planning")
    assert resolve_profile(budget, "asr") == resolve_profile(first, "asr")


@pytest.mark.parametrize(
    "mutation",
    [
        {"device": "cpu", "compute_type": "float16"},
        {"device": "auto"},
        {"word_timestamps": False},
        {"cpu_threads": 0},
    ],
)
def test_local_invalid_options_fail(mutation, local_bailian_data, write_config):
    local_bailian_data["profiles"]["speech"]["options"].update(mutation)
    with pytest.raises(ConfigError):
        load_config(write_config(local_bailian_data), {"TEST_BAILIAN_KEY": "key"})


def test_local_cannot_masquerade_as_cloud_or_video(local_bailian_data, write_config):
    local_bailian_data["roles"]["clip_review"] = "speech"
    with pytest.raises(ConfigError, match="clip_review"):
        load_config(write_config(local_bailian_data), {"TEST_BAILIAN_KEY": "key"})


def test_registry_resolves_local_and_bailian_without_loading_models(
    local_bailian_data,
    write_config,
):
    from auto_clip.providers.registry import ProviderRegistry

    snap = freeze_config(load_config(write_config(local_bailian_data), {"TEST_BAILIAN_KEY": "key"}))
    registry = ProviderRegistry(snap)
    assert (
        type(registry.resolve(resolve_profile(snap, "asr"), "asr")).__name__
        == "LocalWhisperBackend"
    )
    first = registry.resolve(resolve_profile(snap, "edit_planning"), "edit_planning")
    assert type(first).__name__ == "BailianBackend"
    assert first is registry.resolve(resolve_profile(snap, "clip_review"), "clip_review")
    asyncio.run(registry.aclose())
