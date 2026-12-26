from fractions import Fraction

import pytest

from auto_clip.media.timeline import MediaError, decoded_clock

STREAM = {"codec_type": "audio", "time_base": "1/44100", "sample_rate": 44100}


def test_two_sample_mux_jitter_uses_confirmed_presentation_end():
    frames = [{"pts": 228350, "duration": 1022, "nb_samples": 1024},
              {"pts": 229372, "duration": 1025, "nb_samples": 1024}]
    pts, ends = decoded_clock(STREAM, frames)
    assert pts == [228350, 229372]
    assert ends == [Fraction(229372, 44100), Fraction(230396, 44100)]


@pytest.mark.parametrize(("duration", "next_pts"), [(1023, 1022), (1021, 1021)])
def test_inconsistent_or_larger_mux_overlap_is_rejected(duration, next_pts):
    frames = [{"pts": 0, "duration": duration, "nb_samples": 1024},
              {"pts": next_pts, "duration": 1024, "nb_samples": 1024}]
    with pytest.raises(MediaError, match="overlap"):
        decoded_clock(STREAM, frames)


def test_repeated_single_sample_overlaps_are_clipped_without_shifting_pts():
    points = [0, 2047, 4094, 6144]
    frames = [{"pts": point, "nb_samples": 2048} for point in points]
    pts, ends = decoded_clock(STREAM, frames)

    assert pts == points
    assert ends == [Fraction(point, 44100) for point in (2047, 4094, 6142, 8192)]


@pytest.mark.parametrize(("next_pts", "reason"), [(2046, "overlap"), (-1, "Unrecoverable"), (0, "Unrecoverable")])
def test_excess_overlap_and_nonincreasing_audio_pts_still_fail(next_pts, reason):
    frames = [{"pts": point, "nb_samples": 2048} for point in (0, next_pts)]
    with pytest.raises(MediaError, match=reason) as error:
        decoded_clock(STREAM, frames)
    assert error.value.code == "media_failed"
