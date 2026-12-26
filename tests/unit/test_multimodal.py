from types import SimpleNamespace

from auto_clip.enhanced.characters import Cast


def planner(*lines):
    return SimpleNamespace(lines={f"ep-1:u{i}": (i * 2000, i * 2000 + 1700, text)
                                  for i, text in enumerate(lines, 1)})


def test_explicit_alias_and_title_do_not_merge_a_shared_surname():
    index = Cast(planner("I'm Lily Cole.", "Adam Cole, also known as Ace.", "Mr. Cole.", "Ace, wait!"))
    assert "Cole" in index.ambiguous and "Mr. Cole" in index.ambiguous
    assert index.mentions["Adam Cole"]["ep-1:u2"] == "Adam Cole"
    assert index.mentions["Adam Cole"]["ep-1:u4"] == "Ace"
    assert all("ep-1:u3" not in refs for refs in index.mentions.values())


def test_relationship_is_not_a_speaker_or_global_pronoun():
    p = planner("Ryan?", "Ryan Cole, her ex, is in debt.", "She is my boss.")
    cast = Cast(p)
    assert cast.links(set(p.lines)) == [
        {"name": "Ryan Cole", "relation": "ex", "refs": ["ep-1:u2", "ep-1:u1"]}]
    assert not cast.links({"ep-1:u1"})
    assert set(cast.mentions) == {"Ryan Cole"}


def test_state_update_does_not_identify_the_speaker_from_an_address():
    from auto_clip.enhanced.characters import timeline

    p = planner("I'm Nora Hayes.", "Nora, I'm gonna lose my job.", "Nora is raising the kids.")
    p.blocks = [tuple(p.lines)]
    result = timeline(p, Cast(p), [])
    fear, report = result["facts"]
    assert fear["name"] is None and fear["state"] == "fear_of_loss"
    assert report["name"] == "Nora Hayes" and report["state"] == "caregiving"


def test_ambiguous_or_cross_episode_cause_is_not_inferred():
    from auto_clip.enhanced.characters import timeline
    from auto_clip.enhanced.multimodal import dependencies

    p = planner("You're not leaving until it's done.", "You're not leaving until noon.", "The door is locked.")
    p.blocks = [(k,) for k in p.lines]
    p.continuity = SimpleNamespace(local=[])
    p.bounds = SimpleNamespace(order=dict.fromkeys(p.lines, 1))
    p.redundant = set()
    p.x = SimpleNamespace(confirmed=set(p.lines))
    cast = Cast(p)
    states = timeline(p, cast, [])
    assert not dependencies(p, cast, states)
    p.bounds.order["ep-1:u3"] = 2
    assert not dependencies(p, cast, states)
    p.bounds.order["ep-1:u2"] = 2
    assert dependencies(p, cast, states)[0]["refs"] == ["ep-1:u2", "ep-1:u3"]


def test_unreliable_clock_requires_an_independent_confirmation():
    from auto_clip.enhanced.multimodal import _confirmed

    row = {"status": "confirmed", "origin": "local_ocr", "confidence": .98, "pts_ms": 1600,
           "speech_ms": [1000, 2000], "dialogue_id": "e:u1"}
    assert _confirmed(row, "e:u1", (1000, 2000))
    for update in ({"confidence": .89}, {"pts_ms": 2000}, {"dialogue_id": "f:u1"}, {"status": "no_frame"}):
        assert not _confirmed(row | update, "e:u1", (1000, 2000))
    assert _confirmed(row | {"origin": "subtitle_track", "caption_ms": [800, 1300]}, "e:u1", (1000, 2000))


def test_native_visual_clock_requires_unique_matching_speech():
    from auto_clip.enhanced.multimodal import visual_events

    p = planner("The door is locked.", "The door is locked.")
    p.redundant = set()
    p.bounds = SimpleNamespace(dialogue={"ep-1": tuple(p.lines)})
    note = SimpleNamespace(start_ms=2100, end_ms=3600, description="She finds the door locked.")
    src = SimpleNamespace(episode=SimpleNamespace(episode_id="ep-1"), observations=[note],
                          edit_interval=lambda n: n)
    assert visual_events(p, [src], {})[0]["timing"] == "source_overlap"
    note.end_ms = 5200
    assert not visual_events(p, [src], {})


def test_negated_inquiry_is_not_an_instruction():
    from auto_clip.enhanced.characters import timeline

    p = planner("I'm Nora Hayes.", "Don't look into Nora.")
    p.blocks = [tuple(p.lines)]
    assert not timeline(p, Cast(p), [])["facts"]


def test_unrelated_month_and_negated_or_uncertain_events():
    from auto_clip.enhanced.characters import affirmed, timeline

    p = planner("Ada June, her ex.", "I left in June.", "I don't think the door is locked.",
                "The door is not locked.", "Maybe the door is locked.")
    p.blocks = [tuple(p.lines)]
    assert not Cast(p).links(set(p.lines))
    assert not timeline(p, Cast(p), [])["facts"]
    assert not affirmed("threatens", "Nobody threatens him.")
    assert not affirmed("locked", "The door is not locked.")
    assert affirmed("locked", "I don't know why, but the door is locked.")




def test_dynamic_uses_smallest_supported_count_and_ignores_failed_wider_trial(monkeypatch):
    from auto_clip.enhanced import allocation

    def candidate(n):
        return SimpleNamespace(plan=SimpleNamespace(render_map=SimpleNamespace(segments=range(n)), duration_ms=172000))

    policy = SimpleNamespace(model_copy=lambda update: SimpleNamespace(**update))
    for optimum in range(8, 13):
        def search(m, sources, item, policy, gen, record, optimum=optimum, **kwargs):
            limit = policy.max_segments
            if limit > optimum and limit == 12:
                raise ValueError("Invalid wide plan")
            record.update(reason="test", trials=[], after=[min(limit, optimum), limit * 10])
            return candidate(limit)

        monkeypatch.setattr(allocation, "search", search)
        log = {}
        choice = allocation._dynamic(None, (), candidate(8), policy, {}, log, None)
        assert len(choice.plan.render_map.segments) == optimum
        assert len(log["alternatives"]) == 5
        if optimum < 12:
            assert log["alternatives"][-1]["reason"] == "unavailable"
