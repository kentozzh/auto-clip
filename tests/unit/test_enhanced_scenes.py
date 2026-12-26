from dataclasses import replace

from auto_clip.editing.output_first import Observation
from auto_clip.enhanced.contracts import DialogueEvidence
from auto_clip.enhanced.scenes import build_scenes
from tests.unit.test_output_first_edit import source, spoken


def test_scene_context_never_creates_selectable_anchor():
    notes = (Observation(start_ms=0, end_ms=1000, description="An argument"),
             Observation(start_ms=45000, end_ms=90000, description="Too broad"))
    ep = replace(source(1), observations=notes)
    line = DialogueEvidence(episode_id="ep-1", text="Title", start_ms=400, end_ms=600,
                            sources=("subtitle_track",), alignment="supplemental")
    groups = build_scenes((ep, source(2)), [line])
    assert groups[0].entry_ids == ("ep-1:v1",)
    assert groups[0].context == ("caption: Title",)
    assert not groups[-1].exit_ids and "Too broad" in str(groups[-1].context)
    assert build_scenes((spoken(source(1), (1500, 2000)),))[0].dialogue_ids == ("ep-1:u1",)
