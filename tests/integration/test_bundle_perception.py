"""Real media from two episodes stays separate through P1 and per-episode P2."""

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta

import pytest

from auto_clip.config import freeze_config, load_config
from auto_clip.models import InputAsset, InputBundle, InputEpisode
from auto_clip.providers.base import CallResult
from auto_clip.providers.registry import ProviderRegistry
from tests.fixtures.build_media import build_media


class Recorder:
    async def record(self, event):
        pass


class UnderstandingBackend:
    def __init__(self):
        self.requests = []
        self.entered = 0
        self.both_entered = asyncio.Event()

    async def generate(self, request, profile, context):
        self.requests.append(request)
        self.entered += 1
        if self.entered == 2:
            self.both_entered.set()
        await asyncio.wait_for(self.both_entered.wait(), timeout=20)
        return CallResult(
            configured_model=profile.model,
            data={
                "schema_version": "1",
                "source_hash": request.payload["source_hash"],
                "subtitle_presence": "absent",
                "characters": [],
                "uncertain": [],
                "events": [
                    {
                        "event_id": "e1",
                        "start_ms": 0,
                        "end_ms": 15_000,
                        "facts": ["A visible color change occurs"],
                        "action": "The room changes color",
                        "change": "The background becomes blue",
                        "evidence": [
                            {"evidence_id": "e1", "kind": "event", "start_ms": 0, "end_ms": 15_000}
                        ],
                    }
                ],
            },
        )


def test_real_two_episode_bundle_keeps_local_evidence_and_parallel_understanding(
    tmp_path, config_data, write_config, credentials
):
    from auto_clip.media.bundle import prepare_bundle

    paths = [
        build_media(tmp_path / "ep2.mov", audio=False),
        build_media(tmp_path / "ep3.mov", audio=False, vfr=True),
    ]
    episodes = tuple(
        InputEpisode(
            episode_id=f"ep-{index}",
            episode_index=index,
            asset=InputAsset(
                asset_id=f"asset-{index}",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                path=path,
                original_name=path.name,
                size_bytes=path.stat().st_size,
            ),
        )
        for index, path in zip((2, 3), paths, strict=True)
    )
    bundle = InputBundle(episodes=episodes)
    config_data["config_version"] = 2
    config_data["roles"]["arc_linking"] = "video_default"
    snapshot = freeze_config(load_config(write_config(config_data), credentials))
    backend = UnderstandingBackend()
    registry = ProviderRegistry(snapshot, factories={"gemini": lambda connection, profile: backend})
    deadline = datetime.now(UTC) + timedelta(seconds=120)
    evidence = asyncio.run(
        prepare_bundle(
            bundle,
            snapshot,
            registry,
            deadline,
            work_dir=tmp_path / "work",
            job_id="job-1",
            recorder=Recorder(),
        )
    )
    assert evidence.bundle.bundle_hash == bundle.bundle_hash
    assert [item.episode.episode_id for item in evidence.items] == ["ep-2", "ep-3"]
    assert [item.evidence.source_hash for item in evidence.items] == [
        episode.asset.sha256 for episode in episodes
    ]
    assert [item.evidence.events.events[0].event_id for item in evidence.items] == ["e1", "e1"]
    assert all(item.evidence.transcript.empty_reason == "no_audio" for item in evidence.items)
    assert len(backend.requests) == 2
    assert backend.entered == 2
    for episode in episodes:
        folder = f"{episode.episode_index:04d}-{episode.asset.sha256[:12]}"
        assert (tmp_path / "work" / folder / "proxy.mp4").is_file()


def test_parallel_bundle_tasks_cancel_sibling_requests_on_failure():
    from auto_clip.media.bundle import _gather_cancel_on_error

    async def exercise():
        waiting = asyncio.Event()
        cancelled = asyncio.Event()

        async def paid_request():
            waiting.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async def failing_episode():
            await waiting.wait()
            raise RuntimeError("media failure")

        tasks = (asyncio.create_task(paid_request()), asyncio.create_task(failing_episode()))
        with pytest.raises(RuntimeError, match="media failure"):
            await _gather_cancel_on_error(*tasks)
        assert cancelled.is_set()
        assert all(task.done() for task in tasks)

    asyncio.run(exercise())
