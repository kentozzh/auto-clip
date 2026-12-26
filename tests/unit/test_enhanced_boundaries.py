from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from auto_clip.enhanced import boundaries
from auto_clip.enhanced.contracts import DialogueEvidence
from auto_clip.media.timeline import rational
from tests.fixtures.build_media import build_media


def test_reuse_completed_empty_ocr_but_retry_after_timeout(monkeypatch):
    from auto_clip.enhanced import ocr
    from auto_clip.media.timeline import MediaError
    from tests.unit.test_output_first_edit import source

    calls = []
    stored = {}
    cache = SimpleNamespace(
        get=lambda stage, key: stored.get((stage, key)),
        put=lambda lease, stage, key, value: stored.update({(stage, key): value}),
    )

    def scan(*args):
        calls.append(1)
        if len(calls) == 1:
            raise MediaError("job_deadline_exceeded", "timed out")
        return [[1000, []], [1250, []]]

    monkeypatch.setattr(ocr, "_recognize", scan)
    monkeypatch.setattr(ocr, "model_key", lambda env: "weights")
    deadline = datetime.now(UTC) + timedelta(seconds=10)
    for _ in range(3):
        assert boundaries._recognize(source(1), 2500, deadline, cache, None, None) == ()
    assert len(calls) == 2


def test_prioritize_one_side_of_each_provisional_join_and_probe_short_cuts_further():
    def selection(*intervals):
        parts = [SimpleNamespace(episode_id="ep", source_start_ms=a, source_end_ms=b)
                 for a, b in intervals]
        return SimpleNamespace(render_map=SimpleNamespace(segments=parts))

    base = selection((0, 4000), (5000, 15000))
    best = selection((0, 3000), (5000, 6800), (9000, 13000))
    points = boundaries._probe_order([base, best], best)
    assert list(points)[:4] == [("ep", t) for t in (5000, 9000, 3000, 6800)]
    assert points["ep", 5000] == points["ep", 6800] == 1600
    assert points["ep", 4000] == 750


def test_real_vfr_signal_clock_and_silence(tmp_path):
    path = build_media(tmp_path / "scene.mov", vfr=True)
    source = SimpleNamespace(episode=SimpleNamespace(asset=SimpleNamespace(path=path)),
                             timeline=SimpleNamespace(common_origin=rational(0)))
    deadline = datetime.now(UTC) + timedelta(seconds=10)
    assert 16000 in boundaries._signals(source, 16100, deadline)[0]
    assert any(s.start_ms < 1200 < s.end_ms for s in boundaries._signals(source, 1200, deadline)[1])
    assert boundaries._signals(source, 3000, deadline)[1] == ()


def test_track_precedes_ocr_and_no_duplicate_scans(monkeypatch):
    seen = []
    monkeypatch.setattr(boundaries, "_signals", lambda *_: ((), ()))
    monkeypatch.setattr(boundaries, "_recognize", lambda s, ms, *a: seen.append(ms) or ())
    source = SimpleNamespace(episode=SimpleNamespace(episode_id="one",
                             asset=SimpleNamespace(sha256="aa")))
    segments = [SimpleNamespace(episode_id="one", source_start_ms=n, source_end_ms=n+5000)
                for n in (0, 10000, 20000, 30000)]
    plan = SimpleNamespace(render_map=SimpleNamespace(segments=segments))
    lines = (DialogueEvidence(episode_id="one", text="ok", start_ms=0, end_ms=2100,
                              sources=("subtitle_track",), alignment="supplemental"),)
    contexts = boundaries.inspect_cuts((source,), (plan, plan), lines,
                                      deadline_at=datetime.now(UTC)+timedelta(seconds=20))
    assert len(contexts) == 8 and len(seen) == 4
    assert 0 not in seen and contexts[0].origin == "subtitle_track"
    assert not boundaries.inspect_cuts((source,), (plan,), lines, deadline_at=datetime.now(UTC))
