"""Check the audio clock and confidence rules using deterministic, local PCM."""

import wave
from datetime import UTC, datetime, timedelta
from fractions import Fraction

import av
import numpy as np
import pytest

from auto_clip.enhanced.audio_samples import _pcm, sample_speech
from auto_clip.media.timeline import rational
from auto_clip.models import BundleRenderSegment, MediaStream, PreparedMedia, SourceAsset
from tests.unit.test_output_first_edit import source


def _wav(path, samples):
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "uncompressed"))
        file.writeframes(samples.astype("<i2").tobytes())
    return path


@pytest.mark.parametrize("gap", [0, 1, 2, 1024])
def test_native_tick_jitter_at_resampling_boundary_but_not_missing_audio(tmp_path, gap):
    # With a two-tick origin, one and two missing native ticks both leave
    # a one-sample hole in the 8 kHz resampler output.
    path = tmp_path / "clock.nut"
    with av.open(str(path), "w") as mux:
        track = mux.add_stream("pcm_s16le", rate=44100)
        track.layout = "mono"
        for i in range(24):
            packet = av.Packet(np.full(1024, 8192, dtype="<i2").tobytes())
            packet.stream = track
            packet.time_base = Fraction(1, 44100)
            packet.pts = packet.dts = 2 + i * 1024 + (gap if i >= 11 else 0)
            mux.mux(packet)
    samples = _pcm(path, Fraction(1, 10), 350, datetime.now(UTC) + timedelta(seconds=5))
    if gap <= 1:
        assert samples is not None
        np.testing.assert_allclose(samples, 0.25, atol=0.0001)
    else:
        assert samples is None


@pytest.fixture
def clock(tmp_path):
    # Nonperiodic sound makes a wrong source clock or wrong output offset detectable.
    raw = np.random.default_rng(21).integers(-9000, 9000, size=6 * 16000)
    raw[:2300 * 16] = 0
    path = _wav(tmp_path / "original.wav", raw)
    item = source(1)
    audio = MediaStream(stream_index=0, kind="audio", codec="pcm_s16le",
                        time_base=rational(Fraction(1, 16000)), sample_rate=16000, channels=1)
    asset = SourceAsset(**item.episode.asset.model_copy(update={"path": path}).model_dump(),
                        streams=(audio,), duration_ms=6000)
    # The first second precedes common_origin. The retained range begins 500 ms later.
    timeline = item.timeline.model_copy(update={"common_origin": rational(1)})
    media = PreparedMedia(source=asset, timeline=timeline, audio=None, proxy=None)
    part = BundleRenderSegment(
        episode_id="ep-1", episode_index=1, source_hash=asset.sha256,
        source_start_ms=500, source_end_ms=5000, output_start_ms=250, output_end_ms=4750,
        source_start_pts=rational(1500), source_end_pts=rational(6000),
        source_time_base=rational(Fraction(1, 1000)),
    )

    def sample(start, end, *, shift=0, sound="same", timeout=10):
        retained = raw[1500 * 16:]
        if sound == "wrong":
            retained = retained[::-1]
        elif sound == "silent":
            retained = np.zeros_like(retained)
        elif sound == "short":
            retained = retained[:16000]
        output = _wav(tmp_path / "rendered.wav", np.r_[np.zeros((250+shift) * 16), retained])
        return sample_speech(output, media, part, start, end,
                             datetime.now(UTC) + timedelta(seconds=timeout))

    return sample


@pytest.mark.parametrize("shift", [-80, 0, 35, 80])
def test_uses_both_clocks_and_finds_lag_inside_window(clock, shift):
    result = clock(1800, 4100, shift=shift)
    assert result["status"] == "matched"
    assert result["correlation"] > 0.99 and result["lag_ms"] == shift
    assert result["source_ms"] - result["output_ms"] == 250
    assert result["length_ms"] == 1240 and result["sample_rate"] == 8000


def test_source_and_output_windows_at_exact_end_of_file(clock):
    result = clock(4500, 5000)
    assert result["status"] == "matched" and result["lag_ms"] == 0


@pytest.mark.parametrize("options", [{"shift": 100}, {"sound": "wrong"}, {"sound": "silent"}])
def test_wrong_sound_mute_and_excessive_lag_are_not_matches(clock, options):
    result = clock(1600, 2500, **options)
    assert result["status"] == "mismatch" and result["correlation"] < 0.80


@pytest.mark.parametrize("start,end,options,reason", [
    (100, 1900, {}, "outside_segment"),
    (4200, 5100, {}, "outside_segment"),
    (2100, 2140, {}, "too_short"),
    (500, 1100, {}, "quiet_source"),
    (1800, 2900, {"sound": "short"}, "incomplete_audio"),
    (1800, 2900, {"timeout": -1}, "job_deadline_exceeded"),
])
def test_missing_or_ambiguous_audio_is_inconclusive(clock, start, end, options, reason):
    result = clock(start, end, **options)
    assert result["status"] == "insufficient" and result["reason"] == reason
    assert result["correlation"] is None and result["lag_ms"] is None
