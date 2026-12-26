"""Short utterances still need their own sound and frames inside the same edit."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from auto_clip.enhanced import audio_samples, frame_samples
from auto_clip.media.timeline import rational
from tests.unit.test_audio_samples import clock as clock  # noqa: PLC0414 - shared pytest fixture
from tests.unit.test_frame_samples import _parts, _sample, _video


@pytest.mark.parametrize("length", [200, 240, 300, 320, 359])
def test_short_speech_matches_only_the_full_line(clock, length):
    result = clock(2000, 2000 + length, shift=-25)
    assert result["status"] == "matched" and result["lag_ms"] == -25
    assert result["scope"] == "event" and result["independent"]
    assert result["length_ms"] == length
    assert clock(2000, 2000 + length, sound="wrong")["status"] == "mismatch"


@pytest.mark.parametrize("length", [50, 60, 80, 99])
def test_sub_100ms_needs_strong_interior_evidence_at_tight_lag(clock, length):
    result = clock(2000, 2000 + length)
    assert result["status"] == result["event"]["status"] == "matched"
    assert not result["independent"] and result["length_ms"] == 400
    assert clock(2000, 2000 + length, shift=25)["reason"] == "ambiguous_short_alignment"
    assert clock(2000, 2000 + length, sound="wrong")["status"] == "mismatch"
    assert clock(5000 - length, 5000)["reason"] == "too_short"


def test_lag_search_and_context_are_clipped_at_the_segment_boundary(clock):
    result = clock(4760, 5000)
    assert result["status"] == "matched" and result["search_ms"] == [-80, 0]
    assert clock(4760, 5000, shift=25)["status"] == "mismatch"
    result = clock(4900, 5000)
    assert result["status"] == result["event"]["status"] == "matched"
    assert result["scope"] == "event_with_context" and not result["independent"]
    assert result["context_ms"] == [4800, 5000] and result["event_ms"] == [4900, 5000]
    assert result["search_ms"] == [-80, 0]
    assert clock(500, 600)["context_ms"] == [500, 700]
    assert clock(500, 600)["search_ms"] == [0, 80]


@pytest.mark.parametrize("silence", [False, True])
def test_louder_matching_neighbours_cannot_mask_substituted_or_silent_words(monkeypatch, silence):
    rng = np.random.default_rng(42)
    source = rng.normal(0, .2, 8000)
    source[4000:4800] *= 0 if silence else .05
    output = source.copy()
    output[4000:4800] = rng.normal(0, .01, 800)
    media = SimpleNamespace(source=SimpleNamespace(path="src", sha256="a"),
                            timeline=SimpleNamespace(common_origin=rational(0)))
    part = SimpleNamespace(source_hash="a", source_start_ms=0, source_end_ms=1000, output_start_ms=0)

    def pcm(path, start, length, deadline):
        data = source if path == "src" else output
        left = int(start * 8000)
        return data[left:left + length * 8]

    monkeypatch.setattr(audio_samples, "_pcm", pcm)
    deadline = datetime.now(UTC) + timedelta(seconds=5)
    result = audio_samples.sample_speech("out", media, part, 500, 600, deadline)
    assert result["correlation"] > .99  # Context alone would have been accepted.
    assert result["status"] == ("insufficient" if silence else "mismatch")
    assert result["event"]["status"] == result["status"]


def test_picture_needs_real_in_event_frames_even_with_matching_context(tmp_path):
    source, wrong = tmp_path / "original.mp4", tmp_path / "wrong.mp4"
    _video("-f", "lavfi", "-i", "color=red:s=160x90:r=50:d=1", source)
    _video("-i", source, "-vf", "drawbox=c=blue:t=fill:enable='between(t,0.4,0.49)'", wrong)
    media, part = _parts(source, cut=0, output_ms=0, duration=1000)
    result = _sample(source, media, part, 400, 500)
    assert result["scope"] == "event_with_context" and result["context_ms"] == [350, 550]
    assert result["status"] == "matched" and result["event_matches"] > 0
    assert not result["independent"]
    assert all(400 <= f["source_ms"] < 500 for f in result["frames"] if f["in_event"])
    changed = _sample(wrong, media, part, 400, 500)
    assert changed["matches"] >= 3 and changed["status"] == "mismatch"
    assert changed["reason"] == "event_frame"


def test_no_context_across_an_edit_and_no_vote_from_context_alone(monkeypatch):
    media = SimpleNamespace(source=SimpleNamespace(sha256="a"))
    part = SimpleNamespace(source_hash="a", source_start_ms=400, source_end_ms=550, output_start_ms=0)
    assert _sample(None, media, part, 400, 500)["reason"] == "too_short"
    part.source_end_ms = 900

    def context_only(*args, **kwargs):
        return [{"source_ms": at, "output_ms": at - 400, "match": True}
                for at in (510, 530, 570)]

    monkeypatch.setattr(frame_samples, "_compare", context_only)
    result = _sample(None, media, part, 400, 500)
    assert result["context_ms"] == [400, 600]
    assert result["status"] == "insufficient" and result["reason"] == "no_event_frame"


def test_minimum_normal_line_preserves_existing_probe(clock):
    result = clock(2000, 2360)
    assert result["length_ms"] == 200 and result["source_ms"] == 2080
    assert result["search_ms"] == [-80, 80]
