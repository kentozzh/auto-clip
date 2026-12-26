from types import SimpleNamespace

import pytest

from auto_clip.enhanced.contracts import Intent
from auto_clip.enhanced.ending import Ending
from auto_clip.enhanced.exchanges import Exchanges
from auto_clip.enhanced.mainline import _blocks
from tests.unit.test_enhanced_story import episode


def _setup(*, last="Tell me about that recording.", confirmed=True):
    source = episode(
        1, (1000, 3500, "I sent a voice note yesterday."),
        (3700, 5500, "I'll listen to it later."), (54500, 57000, "What do you want?"),
        (57300, 59900, last))
    arcs = Exchanges((source,), Intent(), ("ep-1:u1",) if confirmed else ())
    return Ending(source, arcs, _blocks(source, arcs.lines)), arcs


def _report(hook, arcs, *spans):
    parts = [SimpleNamespace(episode_index=1, source_start_ms=a, source_end_ms=b)
             for a, b in spans]
    plan = SimpleNamespace(render_map=SimpleNamespace(segments=parts))
    seen = arcs._placed([(1, a, b) for a, b in spans])
    return hook.describe(plan, arcs, seen)


def test_hook_requires_setup_and_complete_final_scene():
    hook, arcs = _setup()
    result = _report(hook, arcs, (900, 5600), (54000, 60000))
    assert result["score"] == 2
    assert _report(hook, arcs, (900, 60000)) == result
    assert not _report(hook, arcs, (900, 3500), (3700, 60000))["score"]
    assert result["review"] == ["ep-1:u1", "ep-1:u3", "ep-1:u4"]
    for spans in (((54000, 60000),), ((900, 5600), (57200, 60000)),
                  ((900, 5600), (54000, 57000), (57200, 60000))):
        assert not _report(hook, arcs, *spans)["score"]


@pytest.mark.parametrize("options", [
    {"confirmed": False}, {"last": "Who will be at the airport?"},
    {"last": "That recording is gone."},
])
def test_unrelated_question_or_already_closed_answer_cannot_be_a_hook(options):
    hook, _ = _setup(**options)
    assert not hook.tail


@pytest.mark.parametrize("second,eligible", [
    ("Do you still have the voice memo?", True),
    ("Do you still have the report?", False),
])
def test_unconfirmed_hook_needs_same_topic_in_two_distinct_exchanges(second, eligible):
    src = episode(1, (1000, 3400, "I sent a voice note yesterday."),
                  (3500, 5800, "Where is the recording now?"),
                  (21000, 23500, second), (23700, 27000, "It's safe at my office."),
                  (54500, 57000, "What do you want?"),
                  (57300, 59900, "Tell me about that recording."))
    arcs = Exchanges((src,), Intent())
    hook = Ending(src, arcs, _blocks(src, arcs.lines))
    result = _report(hook, arcs, (900, 6000), (54000, 60000))
    assert hook.repeated == eligible and not arcs.confirmed
    if eligible:
        assert result["basis"] == "repeated_speech"
        assert result["score"] == 1
    else:
        assert not result["score"]
