"""Map trustworthy ASR utterances to an optional English SRT sidecar."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from auto_clip.media.artifacts import artifact_stem
from auto_clip.media.timeline import MediaError, remaining, sha256
from auto_clip.models import BundleEvidence, BundleValidatedPlan, MediaRef, Transcript


def _clock(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def write_bundle_subtitles(
    plan: BundleValidatedPlan,
    evidence: BundleEvidence,
    output_dir: Path,
    deadline_at: datetime,
) -> MediaRef | None:
    """Omit uncertain or cut utterances; never burn captions over source frames."""
    remaining(deadline_at)
    if plan.bundle_hash != evidence.bundle.bundle_hash:
        raise MediaError("candidate_invalid", "Subtitle evidence belongs to another bundle")
    episodes = {item.episode.episode_id: item for item in evidence.items}
    for segment in plan.render_map.segments:
        item = episodes.get(segment.episode_id)
        if item is None or item.evidence.source_hash != segment.source_hash:
            raise MediaError("candidate_invalid", "Subtitle source episode or hash differs")
    return write_subtitles(
        plan, {key: item.evidence.transcript for key, item in episodes.items()},
        output_dir, deadline_at, version=plan.version,
    )


def write_subtitles(
    plan, transcripts: dict[str, Transcript], output_dir: Path, deadline_at: datetime,
    *, version: int = 1,
) -> MediaRef | None:
    remaining(deadline_at)
    cues: list[tuple[int, int, str]] = []
    for segment in plan.render_map.segments:
        transcript = transcripts.get(segment.episode_id)
        if transcript is None or not transcript.trustworthy:
            continue
        for utterance in transcript.utterances:
            if not (
                segment.source_start_ms <= utterance.start_ms
                and utterance.end_ms <= segment.source_end_ms
            ):
                continue
            start = segment.output_start_ms + utterance.start_ms - segment.source_start_ms
            end = segment.output_start_ms + utterance.end_ms - segment.source_start_ms
            text = " ".join(utterance.text.split())
            if text:
                cues.append((start, end, text))
    if not cues:
        return None
    cues.sort(key=lambda item: (item[0], item[1]))
    lines = [
        f"{index}\n{_clock(start)} --> {_clock(end)}\n{text}\n"
        for index, (start, end, text) in enumerate(cues, 1)
    ]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".subtitles-", dir=output_dir) as staging:
        temporary = Path(staging) / "clip.srt"
        temporary.write_text("\n".join(lines), encoding="utf-8-sig")
        digest = sha256(temporary, deadline_at)
        target = output_dir / f"{artifact_stem(plan.candidate_id)}-v{version}.srt"
        temporary.replace(target)
    return MediaRef(path=target, sha256=digest, mime_type="application/x-subrip", kind="subtitle")
