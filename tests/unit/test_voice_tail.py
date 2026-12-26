"""Source-tail detection is conservative about time, picture cuts and evidence."""

import json
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from auto_clip.enhanced import voice_tail
from auto_clip.enhanced.contracts import CutContext
from auto_clip.media.boundaries import DEFAULT_MODEL


@pytest.mark.skipif(not DEFAULT_MODEL.is_file(), reason="Local VAD model required")
def test_vad_reuses_model_and_identical_audio_without_sharing_recurrent_state(monkeypatch, request):
    import onnxruntime as ort

    from auto_clip.enhanced import arc
    from auto_clip.media.timeline import MediaError

    arc._vad.cache_clear()
    request.addfinalizer(arc._vad.cache_clear)
    create = ort.InferenceSession
    sessions, runs = [], []

    def counted(*args, **kwargs):
        session = create(*args, **kwargs)
        sessions.append(session)
        run = session.run

        def infer(*args, **kwargs):
            runs.append(len(runs))
            return run(*args, **kwargs)

        session.run = infer
        return session

    monkeypatch.setattr(ort, "InferenceSession", counted)
    deadline = datetime.now(UTC) + timedelta(seconds=10)
    a = np.random.default_rng(33).normal(0, .1, size=512)
    b = np.zeros_like(a)
    first = arc._probabilities(a, deadline)
    silence = arc._probabilities(b, deadline)
    assert first != silence and len(first) == 2
    assert arc._probabilities(a.copy(), deadline) == first
    assert len(sessions) == 1 and len(runs) == 4
    with pytest.raises(MediaError):
        arc._probabilities(a, datetime.now(UTC))


def _levels():
    pcm = np.full(4096 * 8, .02)
    pcm[3000 * 8:3350 * 8] = .2
    levels = [.99] * 114 + [.10] * 14
    return pcm, levels


def test_require_decay_in_both_speech_and_audio():
    pcm, levels = _levels()
    assert voice_tail._release(pcm, levels, 3200)["decay_ms"] == 448
    assert voice_tail._release(np.full_like(pcm, .1), levels, 3200) is None
    assert voice_tail._release(pcm, [1.] * 128, 3200) is None
    assert voice_tail._release(pcm, [0.] * 128, 3200) is None
    levels[106] = .1
    assert voice_tail._release(pcm, levels, 3200) is None


def _case(entry=False):
    at, end, right = (29440, 42320, 84080) if entry else (9440, 12280, 18400)
    key = "ep-4" if entry else "ep-3"
    asset = NS(sha256="d" * 64, path=Path("example.mp4"))
    speech = NS(utterances=[NS(start_ms=at, end_ms=end, text="Excuse me."),
                            NS(start_ms=right + 20, end_ms=right + 1000, text="Hello!")],
                trustworthy=True, words=[])
    source = NS(episode=NS(episode_id=key, asset=asset), frame_axis=NS(ms=range(0, 96000, 40)),
                transcript=speech, timeline=NS(common_origin=Fraction(0)))
    left_part = NS(episode_id=key, source_hash=asset.sha256, source_start_ms=at, source_end_ms=end)
    right_part = NS(episode_id=key, source_hash=asset.sha256, source_start_ms=right)
    plan = NS(candidate_id="proposed", render_map=NS(segments=[left_part, right_part]))
    point = CutContext(episode_id=key, ms=right if entry else end)
    arc = {}
    if entry:
        arc["proposed"] = {"turn": {"sha256": asset.sha256, "entry": {"edge_ms": at},
                                    "exit": {"edge_ms": end, "quiet_ms": [42080, 42464],
                                             "max_voice_probability": .11}}}
    return plan, source, point, arc


def _measure(plan, src, ctx, arc):
    result = voice_tail.measure(plan, [src], [ctx], datetime.now(UTC) + timedelta(seconds=20), arc)
    json.dumps(result, allow_nan=False)
    return result["edges"]


@pytest.mark.parametrize("entry", [True, False])
def test_only_same_shot_free_frames_with_verified_context(monkeypatch, entry):
    plan, src, ctx, arc = _case(entry)
    pcm, out = _levels()
    levels = [.05] * 106 + [.98] * 22 if entry else out
    monkeypatch.setattr(voice_tail, "_pcm", lambda *a: pcm)
    monkeypatch.setattr(voice_tail, "_probabilities", lambda *a: levels)
    row, = _measure(plan, src, ctx, arc)
    assert row["index"] == 0 and row["source_hash"] == src.episode.asset.sha256
    assert row["side"] == ("in" if entry else "out")
    assert row["target_ms"] in src.frame_axis.ms
    assert not _measure(plan, src, ctx.model_copy(update={"errors": ("missing",)}), arc)
    other = ctx.ms - 40 if entry else ctx.ms + 40
    assert not _measure(plan, src, ctx.model_copy(update={"shot_ms": (other,)}), arc)
    src.transcript.words.append(NS(start_ms=other - 10, end_ms=other + 30))
    assert not _measure(plan, src, ctx, arc)
    src.transcript.words.clear()
    if entry:
        assert not _measure(plan, src, ctx, {})
        assert not voice_tail._lead([.05] * 128, 3200)
    plan.render_map.segments[1].source_hash = "f" * 64
    assert not _measure(plan, src, ctx, arc)


def test_missing_and_invalid_audio_leave_cut_unchanged(monkeypatch):
    args = _case()
    for samples in (None, np.full(4096 * 8, np.nan)):
        monkeypatch.setattr(voice_tail, "_pcm", lambda *a, data=samples: data)
        assert not _measure(*args)

    def unavailable(*args):
        raise OSError("missing model")

    monkeypatch.setattr(voice_tail, "_pcm", unavailable)
    assert not _measure(*args)
