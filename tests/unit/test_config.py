import importlib
import json
import subprocess
import sys

import pytest


def api():
    return importlib.import_module("auto_clip.config")


def test_role_profile_switch_routes_without_code_change(config_data, write_config, credentials):
    c = api()
    before = c.freeze_config(c.load_config(write_config(config_data), credentials))
    config_data["roles"]["edit_planning"] = "editor_fast"
    after = c.freeze_config(
        c.load_config(
            write_config(config_data),
            {
                **credentials,
                "TEST_ALT_KEY": "test-alt-key",
            },
        )
    )
    assert c.resolve_profile(after, "edit_planning").model == "gemini-3.5-flash-lite"
    assert c.resolve_profile(after, "edit_planning").provider == "alternate"
    assert after.config.providers["alternate"].base_url == "https://gateway.example.test/gemini"
    for role in ("asr", "episode_understanding", "clip_review"):
        assert c.resolve_profile(after, role) == c.resolve_profile(before, role)
    assert c.resolve_profile(before, "edit_planning").model == "gemini-3.8-flash"


def test_only_selected_credentials_are_read(config_data, write_config, credentials):
    class TrackingEnv(dict):
        def get(self, key, default=None):
            assert key != "TEST_ALT_KEY", "Unused credentials must not be read"
            return super().get(key, default)

    c = api()
    config_data["roles"]["clip_review"] = "video_default"
    c.load_config(write_config(config_data), TrackingEnv(credentials))


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_or_blank_selected_key_fails(value, config_data, write_config, credentials):
    c = api()
    credentials["TEST_GEM_KEY"] = value
    with pytest.raises(c.ConfigError, match="providers.vision.api_key_env"):
        c.load_config(write_config(config_data), credentials)


@pytest.mark.parametrize(
    "path,value,expected",
    [
        (("providers", "vision", "type"), "unknown", "providers.vision.type"),
        (("profiles", "video_default", "model"), "not-a-model", "profiles.video_default.model"),
        (("profiles", "video_default", "provider"), "missing", "profiles.video_default.provider"),
        (("roles", "clip_review"), "asr_default", "roles.clip_review"),
        (("roles", "asr"), "missing", "roles.asr"),
        (("profiles", "video_default", "options"), {"thinking_level": "minimal"}, "thinking_level"),
        (("profiles", "editor_fast", "options"), {"fake_option": 1}, "fake_option"),
        (("providers", "vision", "max_retries"), 2, "max_retries"),
        (("providers", "vision", "request_timeout_s"), True, "request_timeout_s"),
        (("providers", "vision", "base_url"), "https://u:secret@example.test", "base_url"),
        (("providers", "vision", "base_url"), "https://example.test/?key=secret", "base_url"),
        (("profiles", "asr_default", "options"), {"utterances": False}, "utterances"),
        (("config_version",), True, "config_version"),
        (("output",), {"max_duration_ms": 60000}, "max_duration_ms"),
        (("output",), {"max_duration_ms": 58000.5}, "max_duration_ms"),
        (("output",), {"preferred_duration_ms": [45000, 25000]}, "preferred_duration_ms"),
        (("output",), {"max_segments": 4}, "max_segments"),
        (("output",), {"subtitle_mode": "burn"}, "subtitle_mode"),
        (("budgets",), {"review": 3}, "review"),
    ],
)
def test_bad_configuration_is_rejected(
    path, value, expected, config_data, write_config, credentials
):
    c = api()
    item = config_data
    for key in path[:-1]:
        item = item[key]
    item[path[-1]] = value
    with pytest.raises(c.ConfigError, match=expected):
        c.load_config(write_config(config_data), credentials)


@pytest.mark.parametrize(
    "text",
    [
        "roles: {}\nroles: {}\n",
        "roles:\n  asr: one\n  asr: two\n",
        "profiles:\n  x: {}\n  x: {}\n",
        "profiles:\n  x:\n    options:\n      video_fps: 1\n      video_fps: 2\n",
    ],
)
def test_duplicate_yaml_keys_are_rejected(text, tmp_path):
    c = api()
    path = tmp_path / "duplicates.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(c.ConfigError, match="duplicate.*line"):
        c.load_config(path, {})


def test_snapshot_immutable_and_secret_free(config_data, write_config, credentials):
    c = api()
    config = c.load_config(write_config(config_data), credentials)
    snapshot = c.freeze_config(config)
    initial_json = snapshot.model_dump_json()
    for secret in credentials.values():
        assert secret not in initial_json + repr(config) + repr(snapshot)
    with pytest.raises((TypeError, ValueError)):
        snapshot.config.profiles["injected"] = snapshot.config.profiles["editor_default"]
    with pytest.raises((TypeError, ValueError)):
        snapshot.config.providers["vision"].base_url = "https://changed.test"
    with pytest.raises((TypeError, ValueError)):
        snapshot.config.profiles["video_default"].options.thinking_level = "high"
    with pytest.raises(TypeError):
        snapshot.config.output.preferred_duration_ms[0] = 1
    exported = snapshot.model_dump(mode="json")
    exported["config"]["profiles"]["video_default"]["model"] = "changed"
    assert snapshot.model_dump_json() == initial_json
    assert c.ConfigSnapshot.model_validate_json(initial_json) == snapshot


def test_snapshot_hash_is_semantic_and_checks_integrity(config_data, write_config, credentials):
    c = api()
    first = c.freeze_config(c.load_config(write_config(config_data), credentials))
    config_data["providers"] = dict(reversed(list(config_data["providers"].items())))
    second = c.freeze_config(c.load_config(write_config(config_data), credentials))
    assert first.sha256 == second.sha256
    tampered = json.loads(first.model_dump_json())
    tampered["config"]["providers"]["vision"]["request_timeout_s"] = 80
    with pytest.raises(ValueError):
        c.ConfigSnapshot.model_validate(tampered)


def test_source_duration_limit_preserves_old_snapshots_and_hashes_custom_limits(config_data):
    c = api()
    config_data["config_version"] = 2
    config_data["execution"] = {"job_timeout_s": 1800}
    original = c.freeze_config(c.AppConfig.model_validate(config_data))
    stored = original.model_dump(mode="json")
    assert "max_source_duration_s" not in stored["config"]["execution"]
    assert c.ConfigSnapshot.model_validate(stored).config.execution.max_source_duration_s == 300

    config_data["execution"]["max_source_duration_s"] = 300
    assert c.freeze_config(c.AppConfig.model_validate(config_data)).sha256 == original.sha256
    config_data["execution"]["max_source_duration_s"] = 600
    extended = c.freeze_config(c.AppConfig.model_validate(config_data))
    assert extended.sha256 != original.sha256
    assert c.ConfigSnapshot.model_validate_json(
        extended.model_dump_json()
    ).config.execution.max_source_duration_s == 600
    stored["config"]["execution"]["max_source_duration_s"] = 600
    with pytest.raises(ValueError, match="checksum mismatch"):
        c.ConfigSnapshot.model_validate(stored)


@pytest.mark.parametrize("value", [0, -1, True, 300.5, "600"])
def test_source_duration_limit_requires_positive_integer(value):
    with pytest.raises(ValueError, match="max_source_duration_s"):
        api().ExecutionConfig(max_source_duration_s=value)


@pytest.mark.parametrize("bad_yaml", [False, True])
def test_error_does_not_echo_secret_input(bad_yaml, config_data, write_config, credentials):
    c = api()
    secret = "NEVER-ECHO-THIS-SECRET-4d8c"
    config_data["providers"]["vision"]["api_key"] = secret
    path = write_config(config_data)
    if bad_yaml:
        path.write_text("api_key: [" + secret, encoding="utf-8")
    with pytest.raises(c.ConfigError) as error:
        c.load_config(path, credentials)
    assert secret not in str(error.value)
    assert secret not in repr(error.value)
    assert error.value.__cause__ is None


def test_lower_budgets_and_shorter_preference_allowed(config_data, write_config, credentials):
    c = api()
    config_data["budgets"] = {"planning": 1, "review": 1, "renders": 1, "recovery_rounds": 0}
    config_data["output"] = {"max_duration_ms": 25000, "preferred_duration_ms": [15000, 22000]}
    config = c.load_config(write_config(config_data), credentials)
    assert config.budgets.recovery_rounds == 0
    assert config.output.max_duration_ms == 25000


def test_cli_preflight_exit_status_and_no_secrets(
    config_data, write_config, credentials, monkeypatch
):
    for key, value in credentials.items():
        monkeypatch.setenv(key, value)
    path = write_config(config_data)
    good = subprocess.run(
        [sys.executable, "-m", "auto_clip", "check-config", "--config", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert good.returncode == 0, good.stderr
    assert "edit_planning" in good.stdout and "gemini-3.8-flash" in good.stdout
    assert "not contacted" in good.stdout
    monkeypatch.delenv("TEST_GEM_KEY")
    bad = subprocess.run(
        [sys.executable, "-m", "auto_clip", "check-config", "--config", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0 and "providers.vision.api_key_env" in bad.stderr
    for secret in credentials.values():
        assert secret not in good.stdout + good.stderr + bad.stdout + bad.stderr


@pytest.mark.parametrize("value", [[], {}, None, 3, True])
def test_non_string_model_is_configuration_error(value, config_data, write_config, credentials):
    c = api()
    config_data["profiles"]["video_default"]["model"] = value
    with pytest.raises(c.ConfigError, match="profiles.video_default.model"):
        c.load_config(write_config(config_data), credentials)


@pytest.mark.parametrize("example", ["config/example.yaml", "config/legacy-example.yaml"])
def test_static_preflight_example_never_opens_network(monkeypatch, capsys, example):
    import socket

    from auto_clip.cli import main

    def network_forbidden(*args, **kwargs):
        pytest.fail("Static preflight must not contact a provider")

    monkeypatch.setattr(socket.socket, "connect", network_forbidden)
    monkeypatch.setattr(socket, "create_connection", network_forbidden)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "local-test-dg")
    monkeypatch.setenv("GEMINI_API_KEY", "local-test-gem")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "local-test-bailian")
    assert main(["check-config", "--config", example]) == 0
    assert "not contacted" in capsys.readouterr().out
