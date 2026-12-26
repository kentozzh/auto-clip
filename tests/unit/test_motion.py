"""Motion evidence requires real frame timestamps and an independent audio release."""

import json
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from auto_clip.enhanced import motion


def _source(path=None):
    return SimpleNamespace(episode=SimpleNamespace(asset=SimpleNamespace(path=path)),
                           timeline=SimpleNamespace(common_origin=Fraction(0)))


def _sequence():
    result = []
    for t in range(520, 2200, 40):
        row = {"at": t, "features": 60, "difference": 2., "changed": .01, "correlation": .96,
               "dx": 0., "dy": 0., "residual": .7, "moving": .04}
        if t in {1000, 1800}:
            row.update(difference=39., correlation=.13, changed=.66, residual=22.)
        if 1040 <= t <= 1120:
            row.update(moving=.33, residual=2.5, difference=10., correlation=.8, changed=.18)
        result.append(row)
    return result


def _trial(monkeypatch, rows, audio):
    monkeypatch.setattr(motion, "measure", lambda *args: rows)
    monkeypatch.setattr(motion, "_pcm", lambda *args: audio)
    return motion.probe(_source(), 1160, datetime.now(UTC) + timedelta(seconds=1))


def _audio():
    samples = np.ones(1640 * 8) * .02
    samples[680 * 8:800 * 8] = .3
    return samples


def test_shot_is_not_selected_as_movement_and_tail_follows_sound(monkeypatch):
    result = _trial(monkeypatch, _sequence(), _audio())
    assert result["status"] == "confirmed"
    assert 1000 == result["start_ms"] < result["peak_ms"] <= 1120
    assert result["sound_ms"] == 1200
    assert 1320 < result["release_ms"] < result["next_shot_ms"] == 1800
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("failure", ["missing", "flat", "one_frame", "long_sound", "nan", "camera_pan",
                                     "little_texture", "one_moving_frame", "no_release", "no_next_shot"])
def test_uncertain_evidence_fails_closed(monkeypatch, failure):
    rows, audio = _sequence(), _audio()
    if failure == "missing":
        audio = None
    elif failure == "flat":
        audio[:] = .1
    elif failure == "one_frame":
        audio[:] = .02
        audio[680 * 8:700 * 8] = .3
    elif failure == "long_sound":
        audio[680 * 8:] = .3
    elif failure == "nan":
        audio[-1] = np.nan
    elif failure == "no_next_shot":
        rows = [r for r in rows if r["at"] < 1800]
    else:
        for row in rows:
            if failure == "camera_pan":
                row.update(dx=3., dy=4., residual=.1, moving=0.)
            if failure == "little_texture":
                row["features"] = 2
            if failure == "one_moving_frame" and row["at"] != 1040:
                row["moving"] = 0.
            if failure == "no_release" and row["at"] > 1120:
                row["residual"] = 3.
    result = _trial(monkeypatch, rows, audio)
    assert result["status"] != "confirmed" and result["reason"]
    assert "release_ms" not in result


def test_caption_band_alone_does_not_count_as_foreground():
    empty = np.zeros((168, 96), dtype=np.uint8)
    caption = empty.copy()
    caption[114:128, 2:94:4] = 255
    row = motion._pair(empty, caption)
    assert row["changed"] == 0 and not motion._active(row) and not motion._shot(row)
