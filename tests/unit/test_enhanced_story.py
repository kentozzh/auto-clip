from dataclasses import replace

from auto_clip.editing.output_first import Observation, compile_edits
from auto_clip.enhanced.contracts import Candidate, Intent, Link
from auto_clip.enhanced.highlights import coverage
from auto_clip.enhanced.story import local_intent, parse_intent
from auto_clip.models import Transcript, Utterance, Word
from tests.unit.test_output_first_edit import source


def episode(index, *rows):
    words = tuple(Word(
        word_id=f"w{i}", raw_text=text, display_text=text, confidence=.9,
        utterance_id=f"u{i}", start_ms=start, end_ms=end,
    ) for i, (start, end, text) in enumerate(rows, 1))
    transcript = Transcript(
        trustworthy=True, words=words, utterances=tuple(Utterance(
            utterance_id=w.utterance_id, text=w.raw_text, start_ms=w.start_ms, end_ms=w.end_ms,
            word_ids=(w.word_id,),
        ) for w in words),
    )
    return replace(source(index, end=60000, step=100), transcript=transcript)


def candidate(sources, first="ep-2:u2"):
    plans, errors = compile_edits(
        {"candidates": [{"segments": [
            {"first": "ep-1:u1", "last": "ep-1:u2"}, {"first": first, "last": "ep-2:u2"},
        ]}]}, sources, "a" * 64, max_segments=8, max_candidates=3, evidence_anchored=True,
    )
    assert not errors
    return Candidate(plan=plans[0])


def test_filters_unavailable_references_and_isolates_invalid_proposals():
    a = replace(episode(1, (1000, 2000, "Where?")), observations=(
        Observation(start_ms=0, end_ms=45_000, description="Broad context."),
    ))
    b = episode(2, (1000, 2000, "They found the stolen watch."))
    first, last = "ep-1:u1", "ep-2:u1"
    valid = [{"first": first, "last": first}, {"first": last, "last": last}]
    raw = {
        "opening": first, "ending": last, "state": "revealed",
        "links": [
            {"cause": last, "effect": first}, {}, {"cause": first, "effect": last},
            {"cause": first, "effect": last},
        ],
        "highlights": [first, "ep-1:v1", {}, last, "ep-9:u1", last], "required": [first],
        "candidates": [{"segments": valid[::-1]}, {"segments": valid}],
    }
    checked = parse_intent(raw, (a, b))
    assert checked.highlights == (first, last) and checked.state == "revealed"
    assert checked.links == (Link(cause=first, effect=last),)
    assert len(checked.candidates) == 1 and checked.candidates[0].segments[0].first == first
    raw["candidates"] = [{"segments": [valid[0], {"first": first, "last": last}]}]
    assert parse_intent(raw, (a, b)).candidates == ()


def test_a_search_or_acknowledgement_is_not_an_answer():
    sources = (episode(1, (1000, 3000, "Where did it go?")), episode(
        2, (1000, 2000, "Find the watch."), (2500, 4000, "Yes, sir."),
        (4500, 6000, "We never found the watch."),
    ))
    for index in (1, 2, 3):
        ending = f"ep-2:u{index}"
        intent = parse_intent({
            "state": "resolved", "ending": ending, "links": [{"cause": "ep-1:u1", "effect": ending}],
        }, sources)
        assert intent.state not in {"revealed", "resolved"}
    assert parse_intent({"links": None, "required": {}, "ending": []}, sources) == Intent()


def test_direct_reply_before_next_episode_entry_affects_render_coverage():
    sources = (episode(1, (2000, 3000, "Look."), (57000, 59600, "Tell me right now!")),
               episode(2, (6000, 8000, "Wait, I can explain."), (9500, 11000, "His house.")))
    base = candidate(sources)
    hint = local_intent(sources, base)
    assert Link(cause="ep-1:u2", effect="ep-2:u1") in hint.links
    assert coverage(base.plan, sources, hint)["links"] == 0
    edited = candidate(sources, "ep-2:u1")
    assert coverage(edited.plan, sources, hint)["links"] == 1


def test_missing_adjacent_reply_and_no_inference_from_a_gap_alone():
    first = episode(1, (1200, 1600, "Listen."), (1900, 3500, "Will you stay?"),
                    (3650, 4100, "No."))
    second = episode(2, (5000, 7000, "Okay."), (8100, 8800, "His car."))
    sources = (first, second)
    hint = local_intent(sources, candidate(sources))
    assert hint.links == (Link(cause="ep-1:u2", effect="ep-1:u3"),)
    unrelated = episode(1, (1200, 1600, "Listen."), (1900, 3500, "He left."),
                        (3650, 4100, "And so did I."))
    sources = (unrelated, second)
    assert not local_intent(sources, candidate(sources)).links


def test_recap_may_be_split_across_lines_but_single_words_do_not_count():
    sources = (episode(1, (51000, 55300, "It was only a test"), (55400, 59800, "of my patience.")),
               episode(2, (1500, 4300, "A test of my patience!"), (5600, 6200, "Patience!")))
    base = candidate(sources, "ep-2:u1")
    hint = local_intent(sources, base)
    assert hint.redundant == ("ep-2:u1",)
    assert coverage(base.plan, sources, hint)["redundant"] == 1
    shortened = candidate(sources)
    assert coverage(shortened.plan, sources, hint)["redundant"] == 0


def test_opening_and_ending_must_be_near_actual_render_edges():
    sources = (
        episode(1, (1000, 2500, "Good morning."), (26000, 27000, "The ruling came.")),
        episode(2, (1800, 3000, "What happened?"), (32500, 33600, "They lost.")),
    )
    selected = candidate(sources, "ep-2:u1")
    intent = Intent(
        opening="ep-1:u2", ending="ep-2:u1",
        required=("ep-1:u2", "ep-2:u1"), highlights=("ep-1:u1", "ep-2:u2"),
    )
    assert coverage(selected.plan, sources, intent) == {
        "links": 0, "required": 2, "opening": 0, "ending": 0, "highlights": 2, "redundant": 0,
    }
    exact = intent.model_copy(update={"opening": "ep-1:u1", "ending": "ep-2:u2"})
    scores = coverage(selected.plan, sources, exact)
    assert scores["opening"] == scores["ending"] == 1
