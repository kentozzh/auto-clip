from types import SimpleNamespace

from auto_clip.enhanced.contracts import Anchor
from auto_clip.enhanced.duration import Bounds
from auto_clip.enhanced.narrative import Bridge, _bridges, _command_scene, _variants
from auto_clip.enhanced.states import turns
from tests.unit.test_enhanced_story import episode


def _context(*texts):
    source = episode(1, *((1000 + 2000 * i, 2200 + 2000 * i, text) for i, text in enumerate(texts)))
    keys = tuple(f"ep-1:u{i+1}" for i in range(len(texts)))
    plan = SimpleNamespace(
        lines={k: (u.start_ms, u.end_ms, u.text)
               for k, u in zip(keys, source.transcript.utterances, strict=True)},
        bounds=Bounds((source,)), blocks=[keys[:1], keys[1:]],
    )
    return plan, keys


def test_antecedent_stays_with_whole_sentence_and_never_crosses_a_scene_boundary():
    p, keys = _context("Who?", "I need", "you right now.", "Above all, I need your trust.")
    anchors = tuple(Anchor(first=k, last=k) for k in (keys[0], keys[-1]))
    assert next(_bridges(p, anchors)).refs == keys[1:3]
    p.blocks = [keys[:3], keys[3:]]
    assert not list(_bridges(p, anchors))


def test_an_order_to_find_the_others_needs_its_subject_and_a_reply():
    assert not _command_scene(["Where did she go?", "I have no money."])
    assert not _command_scene(["Find me the book.", "I have no money."])
    assert not _command_scene(["Find me the others.", "Yes, sir."])
    assert not _command_scene(["Someone stole it.", "Find me the others.", "Silence."])
    assert _command_scene(["More escaped.", "Find me the others.", "Yes, sir."])


def test_no_donor_from_confirmed_or_unrelated_dialogue(monkeypatch):
    p, keys = _context("Who?", "Bad news.", "They left.", "Sorry, sister.", "I'm sorry sister.",
                       "I need help.", "Most of all I need your trust.")
    anchors = (Anchor(first=keys[0], last=keys[0]), Anchor(first=keys[1], last=keys[4]),
               Anchor(first=keys[-1], last=keys[-1]))
    bridge = Bridge("antecedent", 2, keys[5:6], keys[5:], True)
    monkeypatch.setattr(p.bounds, "estimate", lambda _: 190000)
    assert len(list(_variants(p, anchors, bridge, set()))) == 2
    assert len(list(_variants(p, anchors, bridge, {keys[3]}))) == 1
    p.lines[keys[4]] = (9000, 10200, "I have the papers.")
    assert len(list(_variants(p, anchors, bridge, set()))) == 1
    p.lines[keys[3]] = (7000, 8200, "Sorry boss, I lied.")
    p.lines[keys[4]] = (9000, 10200, "Sorry boss, I sold the company.")
    assert len(list(_variants(p, anchors, bridge, set()))) == 1
    p.lines[keys[3]] = (7000, 8200, "Boss, I'm sorry.")
    p.lines[keys[4]] = (9000, 10200, "I'm sorry boss, I didn't mean to.")
    assert len(list(_variants(p, anchors, bridge, set()))) == 2


def test_scoped_state_needs_consistent_speaker_motive_and_order():
    texts = ("Stay.", "I have no choice.", "I'm leaving.", "I will stay.", "Who is there?")
    p, keys = _context(*texts)
    p.blocks = [keys[:1], keys[1:4], keys[4:]]
    anchors = tuple(Anchor(first=k, last=k) for k in (keys[0], keys[-1]))
    source = episode(1, *((1000 + 2000 * i, 2200 + 2000 * i, text) for i, text in enumerate(texts)))
    local = tuple(turns(p, [source]))
    assert local[0].actor is None and next(_bridges(p, anchors, local)).kind == "state_reversal"
    labels = source.transcript.utterances

    def labeled(ids):
        rows = tuple(u.model_copy(update={"speaker_id": k}) for u, k in zip(labels, ids, strict=True))
        return SimpleNamespace(episode=source.episode, transcript=SimpleNamespace(utterances=rows))

    assert next(turns(p, [labeled("aaaaa")])).actor == "a"
    assert not tuple(turns(p, [labeled("aaaba")]))
    p.lines[keys[3]] = (7000, 8200, "I will never stay.")
    assert not tuple(turns(p, [source]))
    p.lines[keys[3]] = (7000, 8200, "I'll just have to keep putting up with it.")
    assert next(turns(p, [source])).kind == "reversal"
    p.lines[keys[2]] = (5000, 6200, "He is leaving.")
    assert not tuple(turns(p, [source]))
    p.lines[keys[2]] = (5000, 6200, "I quit smoking.")
    assert not tuple(turns(p, [source]))


def test_loss_must_be_asserted_by_the_local_speaker():
    p, keys = _context("Hello.", "I'm gonna lose my job.", "No money left.", "The kids will suffer.")
    assert next(turns(p, [])).kind == "stakes"
    for negative in ("I'm not going to lose my job.", "If I lose my job.", "Will I lose my job?"):
        p.lines[keys[1]] = (3000, 4200, negative)
        assert not tuple(turns(p, []))
