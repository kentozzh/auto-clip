import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from types import SimpleNamespace

import pytest

from auto_clip.enhanced import frame_ocr, ocr
from auto_clip.jobs.store import StaleLeaseError
from auto_clip.media.timeline import MediaError
from tests.fixtures.build_media import build_media
from tests.unit.test_output_first_edit import source


def _deadline():
    return datetime.now(UTC) + timedelta(seconds=60)


def _source(index, tmp_path):
    src = source(index, end=20000, step=100)
    path = tmp_path / f"clip {index}.mp4"
    path.write_bytes(bytes([index]))
    asset = src.episode.asset.model_copy(update={
        "path": path, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })
    return replace(src, episode=src.episode.model_copy(update={"asset": asset}))


@pytest.fixture
def engine(monkeypatch):
    launches = []

    def run(argv, deadline_at, *, env):
        groups = json.loads(argv[-1])
        launches.append(groups)
        return json.dumps([[index, stamp, [["Yes", .98]]] for _, entries in groups
                           for index, stamp in entries])

    monkeypatch.setattr(ocr, "model_key", lambda: "test-weights")
    monkeypatch.setattr(frame_ocr, "run_tool", run)
    return launches


def test_one_launch_caps_unique_requests_and_deduplicates_same_frame(engine, tmp_path):
    sources = [_source(n, tmp_path) for n in range(1, 6)]
    targets = tuple((f"ep-{n}", t) for n in range(1, 6) for t in range(0, 1500, 100))
    samples = frame_ocr.read_frames(sources, targets * 2, deadline_at=_deadline())
    assert len(samples) == 48 and len(engine) == 1
    assert [len(entries) for _, entries in engine[0]] == [12] * 4
    assert samples["ep-1", 100] == (100, (("Yes", .98),))
    points = (("ep-1", 101), ("ep-1", 106), ("ep-1", -1), ("ep-1", 20000), ("missing", 0))
    samples = frame_ocr.read_frames(sources, points, deadline_at=_deadline())
    assert len(samples) == 2 and len(engine[1][0][1]) == 1
    assert samples["ep-1", 101][0] == samples["ep-1", 106][0] == 100


def test_batch_cache_is_scoped_and_bound_to_source(engine, tmp_path):
    src = _source(1, tmp_path)
    memory = {}
    cache = SimpleNamespace(
        scope="batch-a", get=lambda stage, key: memory.get((stage, key)),
        put=lambda lease, stage, key, value: memory.update({(stage, key): value}),
    )

    def read():
        return frame_ocr.read_frames(
            [src], (("ep-1", 830),), deadline_at=_deadline(), cache=cache, lease="worker",
        )

    assert read() == read() and len(engine) == 1
    cache.scope = "batch-b"
    read()
    assert len(engine) == 2
    src.episode.asset.path.write_bytes(b"modified")
    with pytest.raises(MediaError) as error:
        read()
    assert error.value.code == "source_identity_changed"


def test_optional_failures_do_not_hide_stale_leases(monkeypatch, engine, tmp_path):
    src = _source(1, tmp_path)
    targets = (("ep-1", 500),)
    assert not frame_ocr.read_frames([src], targets, deadline_at=datetime.now(UTC))
    with monkeypatch.context() as patch:
        patch.setattr(ocr, "model_key", lambda: "unavailable")
        assert not frame_ocr.read_frames([src], targets, deadline_at=_deadline())
    assert not engine

    def stale(*args):
        raise StaleLeaseError("expired")

    cache = SimpleNamespace(scope="batch", get=lambda *args: None, put=stale)
    with pytest.raises(StaleLeaseError):
        frame_ocr.read_frames([src], targets, cache=cache, lease="worker", deadline_at=_deadline())

    def timeout(*args, **kwargs):
        raise MediaError("job_deadline_exceeded", "timeout")

    monkeypatch.setattr(frame_ocr, "run_tool", timeout)
    assert not frame_ocr.read_frames([src], targets, deadline_at=_deadline())


def test_reject_wrong_pts_or_corrupt_scores_without_losing_other_frames(monkeypatch, engine, tmp_path):
    def worker(argv, *args, **kwargs):
        (_, requests), = json.loads(argv[-1])
        return json.dumps([[0, "999", [["wrong", 1]]], [1, requests[1][1], [["bad", 2]]],
                           [2, requests[2][1], [["valid", .92]]]])

    monkeypatch.setattr(frame_ocr, "run_tool", worker)
    samples = frame_ocr.read_frames(
        [_source(1, tmp_path)], tuple(("ep-1", n) for n in (0, 500, 1000)), deadline_at=_deadline(),
    )
    assert samples == {("ep-1", 1000): (1000, (("valid", .92),))}


def test_worker_seeks_real_vfr_pts_and_survives_bad_episode(tmp_path, monkeypatch):
    path = build_media(tmp_path / "shift.mov", duration=19, vfr=True, offset=True, audio=False)
    def engine(image, cls):
        return [], [("visible", .96)], None

    monkeypatch.setattr(ocr, "_engine", lambda: engine)
    tasks = [[str(tmp_path / "invalid"), [[2, "1"]]],
             [str(path), [[0, "5"], [1, str(Fraction(217, 10))], [3, "22"]]]]
    rows = ocr._batch(tasks, _deadline().timestamp())
    assert [(i, stamp) for i, stamp, _ in rows] == [(0, "5"), (3, "22")]
