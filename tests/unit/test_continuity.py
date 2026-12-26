from auto_clip.enhanced.continuity import Continuity
from auto_clip.enhanced.contracts import Intent, Link
from auto_clip.enhanced.exchanges import Exchanges
from tests.unit.test_enhanced_story import episode


def _investigation(*, subject="Sam", extra=(), confirmed=True):
    src = episode(1, (1000, 2400, "Look into Sam. I want the report."),
                  (2560, 3400, "Yes, sir."), (12000, 13200, "I've got it."),
                  (14000, 16100, f"{subject} has been missing since Sunday."), *extra)
    anchors = ("ep-1:u4",) if confirmed else ()
    return Continuity(Exchanges((src,), Intent(required=("ep-1:u1",)), anchors))


def test_require_named_report_with_corroboration_and_the_inquiry():
    links = _investigation()
    assert links.score({"ep-1:u4"}) == (0, 0, -1)
    assert links.score({"ep-1:u1", "ep-1:u2", "ep-1:u3", "ep-1:u4"}) == (0, 2, 0)
    assert all(t.kind != "inquiry_report" for t in _investigation(subject="Jane").local)
    assert all(t.kind != "inquiry_report" for t in _investigation(confirmed=False).local)


def test_multiple_possible_reports_are_not_resolved_by_proximity():
    src = episode(1, (1000, 2400, "Investigate Sam."), (9000, 10300, "I've got it."),
                  (11000, 12500, "Sam isn't here."), (29000, 31200, "I've got it."),
                  (32000, 33500, "Sam went away."))
    x = Exchanges((src,), Intent(required=("ep-1:u1",)), ("ep-1:u3", "ep-1:u5"))
    assert not Continuity(x).local


def test_immediate_reply_and_model_links_are_scored_separately():
    src = episode(1, (12000, 14000, "Will you help me?"),
                  (14200, 16000, "Yes, I'll be there."), (17000, 19200, "We can go now."))
    link = Link(cause="ep-1:u1", effect="ep-1:u3")
    chains = Continuity(Exchanges((src,), Intent(links=(link,)), ("ep-1:u1",)))
    assert chains.score({"ep-1:u1", "ep-1:u2"}) == (0, 1, 0)
    assert chains.score({"ep-1:u3"}) == (0, 0, -1)
    assert chains.report({"ep-1:u1"})[0]["missing"] == ["ep-1:u3"]


def test_uncorroborated_threat_requires_separate_terms_in_adjacent_required_dialogue():
    def infer(text, start=12000):
        src = episode(1, (1000, 3200, "Where is my money?"),
                      (3300, 5200, "The car is worth something."),
                      (5300, 7000, "Get out or else!"), (start, start + 2000, text))
        arcs = Exchanges((src,), Intent(required=("ep-1:u4",)))
        return Continuity(arcs, [("ep-1:u1", "ep-1:u2", "ep-1:u3")]).local

    assert infer("We need money for the car.")[0].kind == "escalation"
    assert not infer("We need money for the train.")
    assert not infer("We need money for the car.", 33000)
