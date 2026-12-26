"""Align supplemental text without granting it a selectable edit reference."""

from auto_clip.enhanced import subtitles
from auto_clip.enhanced.contracts import DialogueEvidence
from auto_clip.jobs.cache import content_key
from auto_clip.media.timeline import MediaError

_TRACK = "enhanced-subtitles"


def _load_track(source, deadline_at, cache, lease):
    key = content_key(_TRACK, {
        "scope": cache.scope if cache else None,
        "source": source.episode.asset.sha256,
        "origin": source.timeline.common_origin.model_dump(),
        "bounds": source.video_presentation.model_dump(),
        "language": "en",
    }, schema_version="track-v1")
    if cache and (saved := cache.get(_TRACK, key)) is not None:
        return saved["lines"]
    try:
        lines = subtitles.track(source, deadline_at)
    except (MediaError, ValueError, OSError, KeyError):
        return ()
    if cache and lease:
        cache.put(lease, _TRACK, key, {"lines": lines})
    return lines


def _speech(source):
    if source.transcript and source.transcript.trustworthy:
        for item in source.transcript.utterances:
            if span := source.edit_interval(item):
                yield DialogueEvidence(
                    episode_id=source.episode.episode_id,
                    evidence_id=f"{source.episode.episode_id}:{item.utterance_id}",
                    start_ms=span.start_ms, end_ms=span.end_ms, text=item.text,
                    sources=("asr",), alignment="asr", selectable=True,
                )


def align(source, lines, origin):
    """Keep both clocks and raw texts. Never let disagreement overwrite a trusted word."""
    speech = tuple(_speech(source))
    if not lines or subtitles.drifted(lines, [(s.start_ms, s.end_ms, s.text) for s in speech]):
        return speech
    statuses = {}
    context = []
    for start, end, text in lines:
        near = [s for s in speech if s.start_ms < end and s.end_ms > start]
        state = "supplemental"
        if near:
            phrase = subtitles.words(text)
            heard = subtitles.words(" ".join(s.text for s in near))
            agree = phrase and any(
                heard[i:i + len(phrase)] == phrase for i in range(len(heard) - len(phrase) + 1)
            )
            state = "consistent" if agree else "conflict"
            for line in near:
                if statuses.get(line.evidence_id) != "conflict":
                    statuses[line.evidence_id] = state
        context.append(DialogueEvidence(
            episode_id=source.episode.episode_id, start_ms=start, end_ms=end, text=text,
            sources=(origin,), alignment=state,
        ))
    return tuple(
        s.model_copy(update={"alignment": statuses[s.evidence_id]})
        if s.evidence_id in statuses else s for s in speech
    ) + tuple(context)


def collect_dialogue(sources, *, deadline_at, cache=None, lease=None):
    rows = []
    for source in sources:
        lines = _load_track(source, deadline_at, cache, lease)
        aligned = align(source, lines, "subtitle_track")
        rows.extend(sorted(aligned, key=lambda r: (r.start_ms, not r.selectable)))
    return tuple(rows)
