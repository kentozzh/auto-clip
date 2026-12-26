"""Physical evidence and join safety tests."""

from auto_clip.enhanced.action_events import _burst


def test_p2_motion_needs_sustained_foreground_in_one_shot():
    rows = [{"at": 1000 + 40 * i, "features": 30, "moving": .3, "residual": 4.0,
             "correlation": .9, "dx": .5, "dy": 1.0} for i in range(7)]
    assert _burst(rows)["start_ms"] == 1000
    assert not _burst(rows[:3])
    assert not _burst([v | {"dx": 8.5} for v in rows])
    assert not _burst([v | {"features": 2} for v in rows])
    assert not _burst([v | {"correlation": .1} if i == 3 else v for i, v in enumerate(rows)])


def test_p4_invalid_motion_timestamp_and_missing_sound_are_rejected():
    import pytest

    from auto_clip.enhanced.contracts import MotionCue

    data = {"episode_id": "ep-3", "source_hash": "a" * 64, "start_ms": 1400, "end_ms": 1800,
            "peak_ms": 1480, "kind": "impact", "sound_ms": 1640}
    assert MotionCue(**data).peak_ms == 1480
    for correction in ({"peak_ms": 1800}, {"sound_ms": None}, {"sound_ms": 1800}, {"sound_ms": 1440}):
        with pytest.raises(ValueError):
            MotionCue(**(data | correction))
