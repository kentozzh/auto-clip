"""Bounded per-episode perception with independent source clocks and workspaces."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

from auto_clip.config import ConfigSnapshot, resolve_profile
from auto_clip.editing.understand import assemble_evidence, understand_episode
from auto_clip.media.boundaries import detect_boundaries
from auto_clip.media.prepare import prepare_media
from auto_clip.media.timeline import MediaError
from auto_clip.models import (
    BundleClipPolicy,
    BundleEvidence,
    EpisodeEvidenceItem,
    InputBundle,
    InputEpisode,
    PreparedMedia,
    Transcript,
)
from auto_clip.providers.base import CallContext, CallRecorder
from auto_clip.providers.registry import ProviderRegistry


async def _gather_cancel_on_error(*tasks: asyncio.Task):
    """Do not leave sibling provider calls running after one episode fails."""
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def prepare_episode(
    item: InputEpisode,
    policy: BundleClipPolicy,
    snapshot: ConfigSnapshot,
    registry: ProviderRegistry,
    deadline_at: datetime,
    *,
    work_dir: Path,
    job_id: str,
    recorder: CallRecorder,
    model_path: Path | None = None,
) -> tuple[PreparedMedia, EpisodeEvidenceItem]:
    """Perceive one source so a bundle runner can reuse unaffected episode work."""
    media = await asyncio.to_thread(prepare_media, item.asset.path, work_dir, policy, deadline_at)
    if media.source.sha256 != item.asset.sha256:
        raise MediaError("input_invalid", "Bundle source content changed after submission")
    video_profile = resolve_profile(snapshot, "episode_understanding")
    asr_profile = resolve_profile(snapshot, "asr")
    video_backend = registry.resolve(video_profile, "episode_understanding")
    boundary_task = asyncio.create_task(
        asyncio.to_thread(detect_boundaries, media, deadline_at, model_path=model_path)
    )
    async def derive_events():
        if media.audio is None:
            transcript = Transcript(empty_reason="no_audio")
        else:
            asr_backend = registry.resolve(asr_profile, "asr")
            asr_result = await asr_backend.transcribe(
                media.audio,
                asr_profile,
                CallContext(job_id, f"{item.episode_id}:asr", deadline_at, "asr", recorder),
            )
            transcript = asr_result.data
        events = await understand_episode(
            media,
            video_backend,
            video_profile,
            CallContext(
                job_id,
                f"{item.episode_id}:understand",
                deadline_at,
                "episode_understanding",
                recorder,
            ),
            transcript=transcript,
        )
        return transcript, events

    boundaries, (transcript, events) = await _gather_cancel_on_error(
        boundary_task, asyncio.create_task(derive_events())
    )
    return media, EpisodeEvidenceItem(
        episode=item,
        evidence=assemble_evidence(media, transcript, boundaries, events),
    )


async def prepare_bundle(
    bundle: InputBundle,
    snapshot: ConfigSnapshot,
    registry: ProviderRegistry,
    deadline_at: datetime,
    *,
    work_dir: Path,
    job_id: str,
    recorder: CallRecorder,
    model_path: Path | None = None,
) -> BundleEvidence:
    """Reuse P1 and episode understanding per source; preserve each local axis."""
    if snapshot.config.config_version != 2 or registry.snapshot.sha256 != snapshot.sha256:
        raise ValueError("bundle perception requires one matching v2 configuration snapshot")
    actual_sizes = []
    for item in bundle.episodes:
        try:
            size = item.asset.path.stat().st_size
        except OSError:
            raise MediaError("input_invalid", "Bundle source is unavailable") from None
        if size != item.asset.size_bytes:
            raise MediaError("input_invalid", "Bundle source size differs from submitted metadata")
        actual_sizes.append(size)
    if sum(actual_sizes) > 2_000_000_000:
        raise MediaError("input_invalid", "Bundle exceeds 2,000,000,000 bytes")

    output = snapshot.config.output
    policy = BundleClipPolicy(
        min_duration_ms=output.min_duration_ms,
        max_duration_ms=output.max_duration_ms,
        preferred_duration_ms=output.preferred_duration_ms,
        max_candidates=output.max_candidates,
        max_segments=output.max_segments,
        max_long_edge=output.max_long_edge,
        subtitle_mode=output.subtitle_mode,
    )
    video_profile = resolve_profile(snapshot, "episode_understanding")
    video_connection = snapshot.config.providers[video_profile.provider]
    parallelism = min(len(bundle.episodes), video_connection.max_concurrency)
    semaphore = asyncio.Semaphore(parallelism)
    work_dir = Path(work_dir)

    async def process(item) -> EpisodeEvidenceItem:
        async with semaphore:
            directory = work_dir / f"{item.episode_index:04d}-{item.asset.sha256[:12]}"
            _, result = await prepare_episode(
                item,
                policy,
                snapshot,
                registry,
                deadline_at,
                work_dir=directory,
                job_id=job_id,
                recorder=recorder,
                model_path=model_path,
            )
            return result

    items = await _gather_cancel_on_error(
        *(asyncio.create_task(process(item)) for item in bundle.episodes)
    )
    return BundleEvidence(bundle=bundle, items=tuple(items))
