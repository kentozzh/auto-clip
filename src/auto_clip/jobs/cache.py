"""Versioned dependency keys and validated reusable stage outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from auto_clip.config import ConfigSnapshot, ModelRole, resolve_profile
from auto_clip.jobs.store import JobLease, JobRecord, JobStore
from auto_clip.providers.base import ProviderError


def content_key(stage: str, material: dict[str, Any], *, schema_version: str = "2") -> str:
    canonical = json.dumps(
        {"schema_version": schema_version, "stage": stage, "material": material},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _profile(snapshot: ConfigSnapshot, role: ModelRole, *, allow_missing_weights=False) -> dict:
    profile = resolve_profile(snapshot, role)
    connection = snapshot.config.providers[profile.provider]
    material = {
        "provider_type": connection.type,
        "base_url": connection.base_url,
        "model": profile.model,
        "options": profile.options.model_dump(mode="json"),
    }
    if connection.type == "faster_whisper":
        from auto_clip.providers.local_model import model_fingerprint
        try:
            material["local_model_fingerprint"] = model_fingerprint(profile.options.model_path)
        except ProviderError:
            if not allow_missing_weights:
                raise
            material["local_model_fingerprint"] = "unavailable"
        material["adapter_version"] = "whisper-1"
    elif connection.type == "bailian":
        material["adapter_version"] = "bailian-1"
    return material


def _prompt(name: str) -> str:
    path = Path(__file__).resolve().parents[1] / "prompts" / name
    return hashlib.sha256(path.read_bytes()).hexdigest()


def perception_key(source_hash: str, snapshot: ConfigSnapshot) -> str:
    return content_key(
        "perception",
        {
            "source_hash": source_hash,
            "asr": _profile(snapshot, "asr"),
            "understanding": _profile(snapshot, "episode_understanding"),
            "prompt": _prompt("understand.md"),
            "max_long_edge": snapshot.config.output.max_long_edge,
            "pipeline_version": "2.1",
        },
    )


def link_key(bundle_hash: str, episode_keys: tuple[str, ...], snapshot: ConfigSnapshot) -> str:
    return content_key(
        "link",
        {
            "bundle_hash": bundle_hash,
            "episode_keys": episode_keys,
            "profile": _profile(snapshot, "arc_linking"),
            "prompt": _prompt("link.md"),
            "window_duration_ms": [
                snapshot.config.output.min_duration_ms, snapshot.config.output.max_duration_ms
            ],
            "pipeline_version": "2.1",
        },
    )


def planning_key(link: str, snapshot: ConfigSnapshot, *, repair_key: str | None = None) -> str:
    return content_key(
        "planning",
        {
            "link": link,
            "profile": _profile(snapshot, "edit_planning"),
            "prompt": _prompt("repair_bundle.md" if repair_key else "plan_bundle.md"),
            "window_prompt": None if repair_key else _prompt("plan_windows.md"),
            "output": snapshot.config.output.model_dump(mode="json", exclude={"video_encoder"}),
            "repair_key": repair_key,
            "pipeline_version": "2.1",
        },
    )


def render_key(plan_hash: str, snapshot: ConfigSnapshot) -> str:
    output = snapshot.config.output
    material = {
        "plan_hash": plan_hash,
        "max_long_edge": output.max_long_edge,
        "subtitle_mode": output.subtitle_mode,
        "renderer_version": "2.3",
    }
    encoder = getattr(output, "video_encoder", "libx264")
    if encoder != "libx264":
        material["video_encoder"] = encoder
    return content_key("render", material)


def review_key(
    clip_hash: str, snapshot: ConfigSnapshot, *, bundle_hash: str, candidate_id: str,
    edit_map_hash: str | None = None,
) -> str:
    return content_key(
        "review",
        {
            "clip_hash": clip_hash,
            "bundle_hash": bundle_hash,
            "candidate_id": candidate_id,
            "edit_map_hash": edit_map_hash,
            "profile": _profile(snapshot, "clip_review"),
            "prompt": _prompt("review.md"),
            "minimum_scores": {
                "opening_hook": 1,
                "comprehensibility": 2,
                "conflict_progression": 1,
                "highlight": 1,
                "ending_suspense": 1,
                "continuity": 1,
            },
            "pipeline_version": "2.1",
        },
    )


def output_perception_key(source_hash: str, snapshot: ConfigSnapshot) -> str:
    from auto_clip.media.output_first import OBSERVATION_SCHEMA, observation_prompt

    understanding = _profile(snapshot, "episode_understanding")
    return content_key(
        "output-perception",
        {
            "source": source_hash,
            "asr": _profile(snapshot, "asr", allow_missing_weights=True),
            "understanding": understanding,
            "prompt": _prompt(observation_prompt(resolve_profile(snapshot, "episode_understanding")).name),
            "output_schema": OBSERVATION_SCHEMA,
            "max_long_edge": snapshot.config.output.max_long_edge,
        },
        schema_version="output-first-3",
    )


def output_planning_key(bundle_hash: str, evidence: tuple[str, ...], snapshot: ConfigSnapshot,
                        *, recovery_job_id: str | None) -> str:
    return content_key("output-planning", {
        "bundle": bundle_hash, "evidence": evidence, "profile": _profile(snapshot, "edit_planning"),
        "prompt": _prompt("plan_output_first.md"), "max_segments": snapshot.config.output.max_segments,
        "max_candidates": snapshot.config.output.max_candidates,
        "preferred_duration_ms": snapshot.config.output.preferred_duration_ms,
        **({
            "editing_strategy": "enhanced", "strategy_prompt": _prompt("edit_variant.md"),
        } if snapshot.config.output.editing_strategy == "enhanced" else {}),
        "recovery_job_id": recovery_job_id,
        **({"review_prompt": _prompt("review_output_first_options.md")} if recovery_job_id else {}),
    }, schema_version="output-first-6")


class CacheStore:
    def __init__(self, store: JobStore, job: JobRecord | None = None):
        self.store = store
        self.scope = (job.batch_id or job.job_id) if job is not None else None
        self.render_dir = (store.root / "work" / job.job_id / "renders" / f"epoch-{job.epoch}"
                           if job else None)

    def _valid_artifacts(self, value: Any) -> bool:
        if isinstance(value, list):
            return all(self._valid_artifacts(item) for item in value)
        if not isinstance(value, dict):
            return True
        if "path" in value and "sha256" in value:
            path = Path(value["path"]).resolve()
            if not path.is_relative_to(self.store.root) or not path.is_file():
                return False
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            if digest.hexdigest() != value["sha256"]:
                return False
        return all(self._valid_artifacts(item) for item in value.values())

    def get(self, stage: str, key: str, *, episode_asset=None) -> dict | None:
        value = self.store.cache_get(stage, key, scope=self.scope)
        if value is not None and episode_asset is not None:
            # The caller verifies the current input under its deadline. A previous
            # window's input path may have been reclaimed or bound to a different ID.
            media = value if stage == "output-media" else value["media"]
            source = media["source"]
            if source["sha256"] != episode_asset.sha256 or source["size_bytes"] != episode_asset.size_bytes:
                return None
            return value if self._valid_artifacts({k: v for k, v in media.items() if k != "source"}) else None
        if value and self.render_dir and stage in {"render", "output-render"}:
            # Another job can reclaim its render, or the user can move a finished
            # file. Each lease must own the verified inputs handed to its runner.
            if self.render_dir.resolve() != self.render_dir:
                return None
            value.pop("subtitle", None)  # Old cache entries can refer to a removed SRT.
            entry = value.get("media")
            if not entry or not entry.get("path") or not entry.get("sha256"):
                return None
            source = Path(entry["path"])
            if source.parent == self.render_dir:
                return value if self._valid_artifacts(entry) else None
            if source.resolve() != source or not (
                source.is_relative_to(self.store.root / "work")
                or source.is_relative_to(self.store.finished_root)
            ):
                return None
            self.render_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.render_dir) as temporary:
                staged = Path(temporary) / "capture"
                try:
                    digest, _ = self.store._copy_checked(source, staged, entry["sha256"])
                except (FileNotFoundError, ValueError):
                    return None
                target = self.render_dir / f"cached-{digest}.mp4"
                staged.replace(target)
                value["media"] = {**entry, "path": str(target)}
            return value
        return value if value is not None and self._valid_artifacts(value) else None

    def put(
        self, lease: JobLease, stage: str, key: str, payload: dict,
        *, episode_checkpoint: tuple[str, dict] | None = None,
    ) -> None:
        if not self._valid_artifacts(payload):
            raise ValueError("cache payload contains an invalid artifact")
        self.store.cache_put(lease, stage, key, payload, episode_checkpoint=episode_checkpoint)
