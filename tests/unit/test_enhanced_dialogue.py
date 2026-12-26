"""Only original ASR evidence can supply new edit anchors."""

import subprocess
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from auto_clip.enhanced import dialogue, ocr, subtitles
from auto_clip.media.timeline import MediaError, rational
from tests.fixtures.build_media import build_media
from tests.unit.test_output_first_edit import source, spoken


def deadline():
    return datetime.now(UTC) + timedelta(seconds=15)


def test_track_uses_common_clock_and_never_replaces_asr(tmp_path):
    video = build_media(tmp_path / "source.mov", duration=7, fps=10, offset=True)
    srt = tmp_path / "source.srt"
    srt.write_text(
        "1\n00:00:06,000 --> 00:00:07,000\nA complete line!\n\n"
        "2\n00:00:08,000 --> 00:00:09,000\nSecond line.\n", encoding="utf8",
    )
    final = tmp_path / "muxed.mkv"
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-copyts", "-i", str(video), "-i", str(srt),
        "-map", "0", "-map", "1", "-c", "copy", str(final),
    ], check=True)
    src = spoken(source(1), (1000, 2000))
    asset = src.episode.asset.model_copy(update={"path": final})
    src = replace(
        src, episode=src.episode.model_copy(update={"asset": asset}),
        timeline=src.timeline.model_copy(update={"common_origin": rational(5)}),
    )
    rows = dialogue.collect_dialogue([src], deadline_at=deadline())
    asr, = [r for r in rows if r.selectable]
    assert asr.evidence_id == "ep-1:u1" and asr.text == "A complete line."
    assert asr.alignment == "consistent"
    lines = [r for r in rows if "subtitle_track" in r.sources]
    assert [(r.start_ms, r.end_ms, r.alignment) for r in lines] == [
        (1000, 2000, "consistent"), (3000, 4000, "supplemental"),
    ]
    assert all(r.evidence_id is None and not r.selectable for r in lines)


def test_batch_cache_rebinds_asr_and_handles_conflicts(monkeypatch):
    requests, memory = [], {}

    def read(src, deadline_at):
        requests.append(src.episode.episode_id)
        return [(1000, 1500, "A different line.")]

    monkeypatch.setattr(subtitles, "track", read)
    cache = SimpleNamespace(
        scope="batch",
        get=lambda stage, key: memory.get((stage, key)),
        put=lambda lease, stage, key, value: memory.update({(stage, key): value}),
    )
    src = spoken(source(1), (1000, 2400))
    for _ in range(2):
        rows = dialogue.collect_dialogue([src], deadline_at=deadline(), cache=cache, lease="worker")
        asr, = [r for r in rows if r.selectable]
        assert asr.evidence_id == "ep-1:u1"
        assert [r.alignment for r in rows] == ["conflict", "conflict"]
    assert requests == ["ep-1"]
    cache.scope = "other"
    dialogue.collect_dialogue([src], deadline_at=deadline(), cache=cache, lease="worker")
    assert len(requests) == 2


def test_non_dialogue_tracks_and_drift(monkeypatch):
    def run(argv, deadline_at):
        assert argv[0] == "ffprobe"
        return '{"streams":[{"index":1,"tags":{"language":"es"}},' \
               '{"index":2,"tags":{"title":"Signs only"}}]}'

    monkeypatch.setattr(subtitles, "run_tool", run)
    assert not subtitles.track(source(1), deadline())
    assert subtitles.drifted(
        [(10_000, 11_000, "Come with me."), (15_000, 16_000, "We must hurry.")],
        [(30_000, 31_000, "Come with me!"), (35_000, 36_000, "We must hurry!")],
    )


def test_track_failure_retains_only_trusted_asr(monkeypatch):
    def failed(*args):
        raise MediaError("media_failed", "no subtitle track")
    monkeypatch.setattr(subtitles, "track", failed)
    src = spoken(source(1), (1000, 1500))
    weak = replace(src, transcript=src.transcript.model_copy(update={"trustworthy": False}))
    rows = dialogue.collect_dialogue([src, weak], deadline_at=deadline())
    assert len(rows) == 1 and rows[0].sources == ("asr",) and rows[0].alignment == "asr"


def test_ocr_uses_actual_vfr_points_and_ignores_flash_or_logo(monkeypatch):
    samples = [
        [t, [["Watermark", .99], ["Stop!", .9 if 2300 <= t < 3100 else .42],
             ["Name", .95 if t == 2520 else .4]]]
        for t in (2000, 2250, 2520, 2760, 3020, 3270, 3520, 3760, 4010, 4260)
    ]

    def recognize(src, start, end, deadline_at, env):
        assert (start, end) == (2000, 8000)
        return samples

    monkeypatch.setattr(ocr, "_recognize", recognize)
    line, = ocr.inspect_one(source(1), 5000, deadline_at=deadline())
    assert (line.text, line.start_ms, line.end_ms) == ("Stop!", 2520, 3270)
    assert line.sources == ("local_ocr",) and line.alignment == "supplemental"
    assert not line.selectable and not line.evidence_id


def test_missing_ocr_environment_no_subprocess(tmp_path):
    assert ocr.model_key(tmp_path) == "unavailable"
    assert ocr.inspect_one(source(1), 100, deadline_at=deadline(), ocr_env=tmp_path) == ()


@pytest.mark.parametrize("ms", [0, 239900])
def test_ocr_timeout_returns_unknown_at_truncated_edges(monkeypatch, ms):
    def timeout(src, start, end, deadline_at, env):
        assert 0 <= start <= ms < end <= 240000 and end - start < 6000
        raise MediaError("job_deadline_exceeded", "worker timeout")
    monkeypatch.setattr(ocr, "_recognize", timeout)
    assert ocr.inspect_one(source(1), ms, deadline_at=deadline()) == ()
