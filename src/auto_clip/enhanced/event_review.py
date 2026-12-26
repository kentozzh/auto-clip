"""Critical evidence must survive ranking, then be visible at its final presentation time."""

from auto_clip.editing.output_first_story import MAX_VISUAL_STORY_ANCHOR_MS, story_evidence
from auto_clip.enhanced.scenes import build_scenes
from auto_clip.enhanced.timing import audit_timing
from auto_clip.media.timeline import remaining


def _retained(plan, evidence):
    return {
        ref: part for part in plan.render_map.segments for ref, span in evidence.items()
        if part.episode_id == span.episode_id
        and part.source_start_ms <= span.start_ms < span.end_ms <= part.source_end_ms
    }


class CriticalEvents:
    """Freeze the reference set before comparing plans, even when a score increases."""

    def __init__(self, base, sources, intent):
        self.evidence = story_evidence(sources, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS)
        seen = set(_retained(base, self.evidence))
        self.required = set(intent.required)
        self.links = [{link.cause, link.effect} for link in intent.links]
        self.locked = self.required & seen
        self.extras = {intent.opening, intent.ending, *intent.highlights}
        self.protected_scenes = []
        for pair in self.links:
            if pair <= seen:
                self.locked.update(pair)
        # When the visual clock failed, a higher score on another episode
        # cannot justify deleting a complete multi-line spoken scene.
        suspect = [src for src in sources if getattr(src, "excluded", ())]
        for scene in build_scenes(suspect):
            turns = seen.intersection(scene.dialogue_ids)
            if len(turns) >= 2 and not turns.issubset(intent.redundant):
                self.protected_scenes.append(turns)

    def assess(self, plan):
        seen = set(_retained(plan, self.evidence))
        lost = self.locked - seen
        for scene in self.protected_scenes:
            if not seen.intersection(scene):
                lost.update(scene)
        cited = {span.evidence_id for _, span in plan.story.references()}
        lost.update(cited - seen)
        cited.update((self.required | self.extras) & seen)
        for pair in self.links:
            if pair <= seen:
                cited.update(pair)
        return tuple(sorted(lost)), tuple(sorted(cited))


def verify_events(output, decision, sources, media, deadline):
    from auto_clip.enhanced.frame_samples import FrameReaders

    with FrameReaders() as readers:
        return _verify_events(output, decision, sources, media, deadline, readers)


def _verify_events(output, decision, sources, media, deadline, readers):
    from auto_clip.enhanced.audio_samples import sample_speech
    from auto_clip.enhanced.frame_samples import sample_event

    views, _ = audit_timing(sources)
    evidence = story_evidence(views, max_visual_ms=MAX_VISUAL_STORY_ANCHOR_MS)
    plan = decision.selected.plan
    placed = _retained(plan, evidence)
    utterances = {
        f"{s.episode.episode_id}:{line.utterance_id}" for s in views if s.transcript
        and s.transcript.trustworthy for line in s.transcript.utterances
    }
    report = {"status": "insufficient", "events": [], "scope": "source_correspondence"}
    refs = decision.review_ids
    if not refs or not plan.story or not {s.evidence_id for _, s in plan.story.references()} <= set(refs):
        report["reason"] = "missing_review_ids"
        return report
    for ref in refs:
        remaining(deadline)
        if ref not in placed:
            report.update(status="mismatch", reason="unverified_interval", evidence_id=ref)
            return report
        span, part = evidence[ref], placed[ref]
        start, end = span.start_ms, span.end_ms
        args = (output, media[part.episode_id], part, start, end, deadline)
        row = {
            "id": ref, "episode_id": part.episode_id, "source_ms": [start, end],
            "output_ms": [part.output_start_ms + t - part.source_start_ms for t in (start, end)],
            "picture": sample_event(*args, readers=readers),
        }
        report["events"].append(row)
        if ref in utterances:
            row["speech"] = sample_speech(*args)
        for kind in ("picture", "speech"):
            if kind in row and row[kind]["status"] != "matched":
                report.update(status=row[kind]["status"], reason=kind, evidence_id=ref)
                return report
    for cue in decision.motion:
        part = next((p for p in plan.render_map.segments if p.episode_id == cue.episode_id
                     and p.source_hash == cue.source_hash
                     and p.source_start_ms <= cue.start_ms and cue.end_ms <= p.source_end_ms), None)
        if part is None:
            report.update(status="mismatch", reason="unverified_motion")
            return report
        args = (output, media[part.episode_id], part, cue.start_ms, cue.end_ms, deadline)
        offset = part.output_start_ms - part.source_start_ms
        check = {"cue": cue.model_dump(mode="json"), "picture": sample_event(*args, readers=readers),
                 "output_ms": [cue.start_ms + offset, cue.end_ms + offset],
                 "output_peak_ms": cue.peak_ms + offset}
        if cue.kind == "impact":
            check["sound"] = sample_speech(*args)
        report.setdefault("motion", []).append(check)
        for kind in ("picture", "sound"):
            if kind in check and check[kind]["status"] != "matched":
                report.update(status=check[kind]["status"], reason="motion_" + kind)
                return report
    report["status"] = "matched"
    return report
