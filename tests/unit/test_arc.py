from types import SimpleNamespace

import numpy as np

from auto_clip.enhanced.arc import _pause
from auto_clip.enhanced.identities import _resolve
from auto_clip.enhanced.peaks import _contrast, adjust


def test_cut_requires_two_sided_speech_and_a_long_quiet_gap():
    word = SimpleNamespace(start_ms=512, end_ms=1472, word_id="w3", raw_text="Mr.")
    ticks = tuple(range(0, 1600, 40))
    signal = [.95] * 20 + [.05] * 20 + [.95] * 8
    row = _pause(word, signal, ticks)
    assert row["quiet_ms"] == [640, 1280] and row["edge_ms"] == 1120
    assert row["onset_ms"] > row["edge_ms"]
    for bad in ([.95] * 48, [.05] * 48, signal[:40] + [.1] * 8,
                [.05] * 40 + [.95] * 8, [.95] * 35 + [.02] * 5 + [.95] * 8):
        assert _pause(word, bad, ticks) is None
    word.raw_text = "unmistakable"
    assert _pause(word, signal, ticks) is None


def test_explicit_names_are_not_voice_or_fuzzy_name_matches():
    lines = ["I'm Ada Cole.", "Ms. Cole, come here.", "Look into Ada.",
             "Adah, get back!", "Ryan Cole, her ex.", "Ryan?", "I have her phone."]
    def resolve(texts):
        return set(_resolve({i: (0, 1200, t) for i, t in enumerate(texts)}))

    names = resolve(lines[:4])
    assert (0, "Ada Cole", "self") in names and (1, "Ada Cole", "title") in names
    assert (2, "Ada Cole", "reference") in names and (3, "Ada Cole", "address") not in names
    shared = resolve(lines)
    assert not any(i in (1, 6) for i, _, _ in shared)
    assert (5, "Ryan Cole", "address") in shared


def test_loud_background_or_an_isolated_cry_cannot_set_the_pace():
    samples = np.sin(2 * np.pi * np.arange(16000) * 600 / 8000) * .1
    intervals = {"warning": (500, 1000)}
    assert abs(_contrast(samples, intervals, intervals)["warning"]) < .1
    samples[4000:8000] *= 4
    assert _contrast(samples, intervals, intervals)["warning"] > 11
    assert not _contrast(samples * 0, intervals, intervals)
    choices = {}
    adjust(choices, [["cry"], ["next"]], [{"kind": "confrontation", "dialogue_ids": ["cry"],
                                            "sound_supported": False}])
    assert not choices
