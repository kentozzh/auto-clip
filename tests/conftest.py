from copy import deepcopy

import pytest
import yaml


@pytest.fixture
def config_data():
    return {
        "config_version": 1,
        "providers": {
            "speech": {"type": "deepgram", "api_key_env": "TEST_DG_KEY"},
            "vision": {"type": "gemini", "api_key_env": "TEST_GEM_KEY"},
            "alternate": {
                "type": "gemini",
                "api_key_env": "TEST_ALT_KEY",
                "base_url": "https://gateway.example.test/gemini",
            },
        },
        "profiles": {
            "asr_default": {"provider": "speech", "model": "nova-3"},
            "video_default": {"provider": "vision", "model": "gemini-3.8-flash"},
            "editor_default": {"provider": "vision", "model": "gemini-3.8-flash"},
            "reviewer_default": {"provider": "vision", "model": "gemini-3.8-flash"},
            "editor_fast": {"provider": "alternate", "model": "gemini-3.5-flash-lite"},
        },
        "roles": {
            "asr": "asr_default",
            "episode_understanding": "video_default",
            "edit_planning": "editor_default",
            "clip_review": "reviewer_default",
        },
    }


@pytest.fixture
def write_config(tmp_path):
    def write(data, name="config.yaml"):
        path = tmp_path / name
        path.write_text(yaml.safe_dump(deepcopy(data), sort_keys=False), encoding="utf-8")
        return path

    return write


@pytest.fixture
def credentials():
    return {"TEST_DG_KEY": "test-secret-dg-83", "TEST_GEM_KEY": "test-secret-gem-42"}


@pytest.fixture
def local_bailian_data(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (weights / name).write_bytes(b"test weights " + name.encode())
    return {
        "config_version": 2,
        "providers": {
            "local": {"type": "faster_whisper", "max_concurrency": 1},
            "cloud": {
                "type": "bailian",
                "api_key_env": "TEST_BAILIAN_KEY",
                "base_url": "https://workspace.example.test/compatible-mode/v1",
            },
        },
        "profiles": {
            "speech": {
                "provider": "local", "model": "small.en",
                "options": {"model_path": str(weights), "device": "cpu", "compute_type": "int8"},
            },
            **{
                name: {"provider": "cloud", "model": "qwen3.8-omni-flash"}
                for name in ("understand", "link", "plan", "review")
            },
        },
        "roles": {
            "asr": "speech", "episode_understanding": "understand", "arc_linking": "link",
            "edit_planning": "plan", "clip_review": "review",
        },
    }
