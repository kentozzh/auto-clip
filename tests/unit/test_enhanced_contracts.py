import pytest
from pydantic import ValidationError

from auto_clip.enhanced.contracts import Anchor, DialogueEvidence, SceneUnit
from auto_clip.jobs.enhanced_state import Journal
from auto_clip.jobs.store import JobStore
from tests.integration.test_bundle_job import snapshot, uploads


def test_only_trusted_dialogue_can_be_selected():
    fields = {"episode_id": "ep-1", "text": "stop", "sources": ("local_ocr",),
                  "start_ms": 1200, "end_ms": 2100, "alignment": "supplemental"}
    assert not DialogueEvidence(**fields).selectable
    with pytest.raises(ValidationError):
        DialogueEvidence(**fields, selectable=True, evidence_id="ep-1:u1")
    with pytest.raises(ValidationError):
        Anchor(first="ep-1:u1", last="ep-2:u1", start_ms=1)


def test_journal_is_bound_to_snapshot_input_and_lease(tmp_path, config_data, write_config, credentials):
    snap = snapshot(config_data, write_config, credentials).with_editing_strategy("enhanced")
    store = JobStore(tmp_path)
    job = store.submit_uploads(uploads(), snap, pipeline="enhanced-1")
    lease = store.claim("test", job_id=job)
    log = Journal(store, lease)
    scene = SceneUnit(episode_id="ep-1", scene_id="s1", start_ms=0, end_ms=300)
    key = log.key("scene", {"version": 1})
    assert log.read("scene", key) is None
    log.save("scene", key, {"scene": scene.model_dump(mode="json")})
    restart = Journal(JobStore(tmp_path), lease)
    assert SceneUnit.model_validate(restart.read("scene", key)["scene"]) == scene
    assert restart.read("scene", restart.key("scene", {"version": 2})) is None
    with store._db() as db:
        db.execute("UPDATE checkpoints SET payload=json_set(payload,'$.value.scene.start_ms', 12)")
    with pytest.raises(ValueError, match="corrupt"):
        restart.read("scene", key)
