"""V2 contracts keep episode provenance and reject v1 reinterpretation."""

from pathlib import Path

import pytest
from pydantic import ValidationError


def _episode(index: int, digest: str):
    from auto_clip.models import InputAsset, InputEpisode

    return InputEpisode(
        episode_id=f"ep-{index}",
        episode_index=index,
        asset=InputAsset(
            asset_id=f"asset-{index}",
            sha256=digest,
            path=Path(f"ep-{index}.mp4"),
            original_name=f"ep-{index}.mp4",
            size_bytes=100,
        ),
    )


def test_v2_config_switches_arc_model_and_keeps_v1_limits(config_data, write_config, credentials):
    from auto_clip.config import ConfigError, freeze_config, load_config, resolve_profile

    config_data["config_version"] = 2
    config_data["roles"]["arc_linking"] = "video_default"
    first = freeze_config(load_config(write_config(config_data), credentials))
    assert first.config.output.max_duration_ms == 179_000
    assert first.config.output.min_duration_ms == 120_000
    assert first.config.output.max_segments == 8
    assert first.config.execution.job_timeout_s == 1800
    assert first.config.budgets.asr == 6
    config_data["roles"]["arc_linking"] = "editor_fast"
    second = freeze_config(
        load_config(write_config(config_data), credentials | {"TEST_ALT_KEY": "key"})
    )
    assert resolve_profile(second, "arc_linking").model == "gemini-3.5-flash-lite"
    assert resolve_profile(first, "edit_planning") == resolve_profile(second, "edit_planning")
    assert first.sha256 != second.sha256

    config_data["roles"].pop("arc_linking")
    current = load_config(write_config(config_data), credentials)
    assert "arc_linking" not in current.roles
    config_data["config_version"] = 1
    config_data["output"] = {"max_duration_ms": 179_000}
    with pytest.raises(ConfigError, match="max_duration_ms"):
        load_config(write_config(config_data), credentials)


def test_bundle_fingerprint_depends_on_order_and_source():
    from auto_clip.models import InputBundle

    a, b = _episode(2, "a" * 64), _episode(3, "b" * 64)
    first = InputBundle(episodes=(a, b))
    assert first.bundle_hash == InputBundle.model_validate_json(first.model_dump_json()).bundle_hash
    assert first.bundle_hash != InputBundle(episodes=(_episode(2, "c" * 64), b)).bundle_hash
    with pytest.raises(ValidationError):
        InputBundle(episodes=(b, a))
    with pytest.raises(ValidationError):
        InputBundle(episodes=(a, _episode(4, "b" * 64)))
    with pytest.raises(ValidationError):
        InputBundle(episodes=(a, _episode(3, "a" * 64)))


def test_v2_render_map_orders_episode_then_local_time():
    from auto_clip.models import BundleRenderMap, BundleRenderSegment

    a, b = "a" * 64, "b" * 64
    first = BundleRenderSegment(
        episode_id="ep-2",
        episode_index=2,
        source_hash=a,
        source_start_ms=100_000,
        source_end_ms=140_000,
        source_start_pts={"numerator": 100_000, "denominator": 1},
        source_end_pts={"numerator": 140_000, "denominator": 1},
        source_time_base={"numerator": 1, "denominator": 1000},
        output_start_ms=0,
        output_end_ms=40_000,
    )
    second = BundleRenderSegment(
        episode_id="ep-3",
        episode_index=3,
        source_hash=b,
        source_start_ms=0,
        source_end_ms=80_000,
        source_start_pts={"numerator": 0, "denominator": 1},
        source_end_pts={"numerator": 80_000, "denominator": 1},
        source_time_base={"numerator": 1, "denominator": 1000},
        output_start_ms=40_000,
        output_end_ms=120_000,
    )
    assert BundleRenderMap(segments=(first, second)).segments[-1].output_end_ms == 120_000
    with pytest.raises(ValidationError):
        BundleRenderMap(segments=(second, first))
    with pytest.raises(ValidationError):
        BundleRenderMap(segments=(first, second.model_copy(update={"output_start_ms": 40_001})))
    with pytest.raises(ValidationError, match="time base"):
        BundleRenderSegment.model_validate(
            first.model_dump() | {"source_time_base": {"numerator": 0, "denominator": 1}}
        )
    with pytest.raises(ValidationError, match="duration"):
        BundleRenderSegment.model_validate(
            first.model_dump() | {"source_end_pts": {"numerator": 150_000, "denominator": 1}}
        )


def test_v2_repair_cannot_introduce_an_unselected_episode():
    from auto_clip.models import (
        BundleClipCandidate,
        BundleQualityAssessment,
        BundleRepairInstruction,
        BundleSourceSegment,
        QualityScores,
    )

    segments = tuple(
        BundleSourceSegment(
            episode_id="ep-2" if i < 4 else "ep-3",
            source_hash="a" * 64 if i < 4 else "b" * 64,
            start_ms=(i % 4) * 10_000,
            end_ms=(i % 4 + 1) * 10_000,
            evidence_ids=(f"event-{i}",),
        )
        for i in range(8)
    )
    base = BundleClipCandidate(
        candidate_id="c1",
        arc_id="arc-1",
        bundle_hash="f" * 64,
        segments=segments,
        quality=BundleQualityAssessment(
            scores=QualityScores(**{name: 2 for name in QualityScores.model_fields})
        ),
        rank=1,
        ranking_reason="coherent arc",
    )
    repair = {
        "candidate_id": "c1",
        "bundle_hash": "f" * 64,
        "defects": ({"code": "candidate_invalid", "stage": "review", "message": "cut"},),
        "allowed_source_ranges": (segments[-1],),
        "version": 2,
        "base_candidate": base,
        "editable_segment_indices": (7,),
    }
    assert BundleRepairInstruction(**repair).editable_segment_indices == (7,)
    alien = segments[-1].model_copy(update={"episode_id": "ep-9", "source_hash": "c" * 64})
    with pytest.raises(ValidationError, match="source"):
        BundleRepairInstruction(**(repair | {"allowed_source_ranges": (alien,)}))


def test_example_config_uses_only_active_v2_roles(monkeypatch):
    from auto_clip.config import load_config

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-bailian")
    config = load_config(Path("config/example.yaml"))
    assert config.config_version == 2
    assert set(config.roles) == {"asr", "episode_understanding", "edit_planning"}
    assert config.output.max_duration_ms == 179_000


def test_story_links_and_source_problems_keep_episode_scope():
    from auto_clip.models import (
        BundleEvidenceLocation,
        BundleProblem,
        StoryAnchor,
        StoryEventLink,
        StoryGraph,
    )

    a = StoryAnchor(episode_id="ep-2", source_hash="a" * 64, event_id="event-1")
    b = StoryAnchor(episode_id="ep-3", source_hash="b" * 64, event_id="event-1")
    loc = BundleEvidenceLocation(
        episode_id="ep-3",
        source_hash="b" * 64,
        evidence_id="event-1",
        kind="event",
        start_ms=1000,
        end_ms=2000,
    )
    link = StoryEventLink(kind="payoff", from_event=a, to_event=b, evidence=(loc,))
    graph = StoryGraph(bundle_hash="f" * 64, event_links=(link,))
    assert graph.event_links[0].to_event.episode_id == "ep-3"
    assert StoryGraph.model_validate_json(graph.model_dump_json()) == graph
    with pytest.raises(ValidationError):
        BundleProblem(
            code="candidate_invalid",
            stage="edit_planning",
            message="missing bridge",
            time_axis="source",
            interval={"start_ms": 1000, "end_ms": 2000},
        )


def test_v2_manifest_binds_ordered_source_list(config_data, write_config, credentials):
    from auto_clip.config import freeze_config, load_config
    from auto_clip.models import BundleJobManifest, InputBundle

    config_data["config_version"] = 2
    config_data["roles"]["arc_linking"] = "video_default"
    snapshot = freeze_config(load_config(write_config(config_data), credentials))
    bundle = InputBundle(episodes=(_episode(2, "a" * 64), _episode(3, "b" * 64)))
    manifest = BundleJobManifest(
        job_id="job-1",
        status="no_suitable_clip",
        bundle_hash=bundle.bundle_hash,
        source_episodes=bundle.episodes,
        config_snapshot=snapshot,
    )
    assert BundleJobManifest.model_validate_json(manifest.model_dump_json()) == manifest
    with pytest.raises(ValidationError, match="bundle_hash"):
        BundleJobManifest(
            job_id="job-1",
            status="no_suitable_clip",
            bundle_hash="f" * 64,
            source_episodes=bundle.episodes,
            config_snapshot=snapshot,
        )
