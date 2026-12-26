from types import SimpleNamespace as NS

from auto_clip.enhanced import allocation


def test_importance_ignores_repetition_and_protects_linked_replies(monkeypatch):
    monkeypatch.setattr(allocation.states, "turns", lambda *_: ())
    planner = NS(
        blocks=[("a", "b"), ("c",), ("d", "e"), ("f",)],
        focus={"a", "e"}, required={"a"}, guard=NS(locked=set()),
        continuity=NS(ids={"d", "e"}, local=[NS(kind="escalation", refs=("d", "e"))]),
        ending=NS(setups=[("c", ("c",))], tail=("f",)),
        intent=NS(opening="a", ending="f", highlights=("e",)),
        x=NS(confirmed={"a", "b"}),
    )
    intro, setup, peak, end = allocation.priorities(planner, ())
    assert intro.roles == ("main", "confirmed") and intro.locked == {"a"}
    assert end.locked == {"f"} and setup.roles == ("setup",)
    assert peak.locked == {"d", "e"} and peak.weight > intro.weight
    planner.x.confirmed.remove("b")
    assert allocation.priorities(planner, ())[0] == intro


def test_water_filling_redistributes_spare_time_without_touching_floors():
    assert allocation.distribute([80, 10], [100, 200], [9, 1], 160) == [100, 60]
    assert allocation.distribute([0, 0], [80, 80], [1, 3], 80) == [20, 60]
    assert allocation.distribute([10, 10], [20, 20], [1, 1], 19) is None
    assert allocation.distribute([0], [30], [1], 34) == [30]
