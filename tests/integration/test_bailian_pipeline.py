"""Real role entry points and HTTP adapter; only remote model responses are simulated."""

import asyncio
import base64
import hashlib
import json
from datetime import UTC, datetime, timedelta

import httpx

from auto_clip.config import BailianOptions, ModelProfile, ProviderConnection
from auto_clip.models import BundleClipPolicy, MediaRef
from auto_clip.providers.base import CallContext
from tests.fixtures.build_media import build_media


class Recorder:
    async def record(self, event):
        pass


def test_qwen_http_adapter_reaches_all_four_pipeline_roles(tmp_path):
    from auto_clip.editing.link import link_story
    from auto_clip.editing.planning import propose_bundle_candidates
    from auto_clip.editing.review import review_bundle_clip
    from auto_clip.editing.understand import understand_episode
    from auto_clip.providers.bailian import BailianBackend
    from auto_clip.providers.http import ProviderHTTP
    from tests.unit import test_bundle_planning as planning
    from tests.unit import test_bundle_review_recovery as review
    from tests.unit import test_episode_evidence as episode
    from tests.unit import test_story_linking as linking

    path = tmp_path / "proxy.mp4"
    path.write_bytes(b"complete audio-video test payload")
    media = MediaRef(
        path=path,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        mime_type="video/mp4",
        kind="video",
    )
    evidence, graph = planning.inputs()
    links = linking.response(linking.bundle_evidence())
    links["event_links"] = [
        {
            "kind": link["kind"],
            "earlier_event": link["to_event" if link["kind"] == "prerequisite" else "from_event"],
            "later_event": link["from_event" if link["kind"] == "prerequisite" else "to_event"],
        }
        for link in links["event_links"]
    ]
    responses = [
        episode.response(episode.event()),
        links,
        {"schema_version": "2", "candidates": [planning.candidate(evidence)], "empty_reason": None},
        review.response(),
    ]
    requests = []

    async def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(responses[len(requests) - 1])},
                    }
                ]
            },
        )

    selected = ModelProfile(provider="bailian", model="qwen3.8-omni-flash")
    connection = ProviderConnection(
        type="bailian", api_key_env="KEY", base_url="https://test.example/v1"
    )

    def context(role):
        return CallContext("job", role, datetime.now(UTC) + timedelta(seconds=60), role, Recorder())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            backend = BailianBackend(
                connection, http=ProviderHTTP(connection, client=client, env={"KEY": "test"})
            )
            result = await understand_episode(
                episode.media().model_copy(update={"proxy": media}),
                backend,
                selected,
                context("episode_understanding"),
            )
            assert result.events[0].event_id == "e1"
            linked = await link_story(
                linking.bundle_evidence(), backend, selected, context("arc_linking")
            )
            assert linked.arcs
            planned = await propose_bundle_candidates(
                evidence, graph, BundleClipPolicy(), backend, selected, context("edit_planning")
            )
            assert len(planned.candidates) == 1 and not planned.rejected
            clip, _, technical, _, _ = review.fixture()
            report = await review_bundle_clip(
                clip.model_copy(update={"media": media}),
                technical,
                BundleClipPolicy(),
                backend,
                selected,
                context("clip_review"),
            )
            assert report.verdict == "pass"

    asyncio.run(run())
    assert len(requests) == 4
    for request in requests:
        assert len(request["messages"]) == 1
    final = requests[-1]["messages"][0]["content"]
    assert len(final) == 2 and final[0]["type"] == "video_url"
    assert "bundle_hash" not in final[-1]["text"] and "arc_id" not in final[-1]["text"]


def test_oversized_inline_video_keeps_complete_audio_and_duration(tmp_path):
    from auto_clip.providers.bailian_media import _probe, media_data_uri

    path = build_media(tmp_path / "source.mov", audio=True)
    original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    media = MediaRef(path=path, sha256=original_hash, mime_type="video/quicktime", kind="video")
    deadline = datetime.now(UTC) + timedelta(seconds=60)
    options = BailianOptions(max_inline_bytes=1000000)
    assert path.stat().st_size * 4 / 3 > options.max_inline_bytes
    uri = asyncio.run(media_data_uri(media, options, deadline))
    assert len(uri.encode()) < options.max_inline_bytes
    transport = tmp_path / "transport.mp4"
    transport.write_bytes(base64.b64decode(uri.split(",", 1)[1]))
    before, after = _probe(path, deadline), _probe(transport, deadline)
    assert any(stream["codec_type"] == "audio" for stream in after["streams"])
    assert abs(float(before["format"]["duration"]) - float(after["format"]["duration"])) < 0.15
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original_hash


def test_inline_reencoding_preserves_vfr_frame_clock(tmp_path):
    from fractions import Fraction

    from auto_clip.media.timeline import run_tool
    from auto_clip.providers.bailian_media import media_data_uri

    path = build_media(tmp_path / "source-vfr.mov", audio=True, vfr=True, audio_delay=0.25)
    media = MediaRef(path=path, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     mime_type="video/quicktime", kind="video")
    deadline = datetime.now(UTC) + timedelta(seconds=60)
    uri = asyncio.run(media_data_uri(media, BailianOptions(max_inline_bytes=1000000), deadline))
    transport = tmp_path / "transport-vfr.mp4"
    transport.write_bytes(base64.b64decode(uri.split(",", 1)[1]))
    def clock(file):
        info = json.loads(run_tool(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_frames", "-show_streams", "-show_entries", "frame=pts:stream=time_base",
            "-of", "json", str(file)], deadline))
        base = Fraction(info["streams"][0]["time_base"])
        return [frame["pts"] * base for frame in info["frames"]]
    assert clock(path) == clock(transport)
