"""Restrict unreliable visual clocks to the archived perception, preserving all IDs."""

import re
from collections import defaultdict
from dataclasses import dataclass, fields
from statistics import median

from auto_clip.editing.output_first import EditSource, Observation
from auto_clip.editing.output_first_story import observation_id
from auto_clip.enhanced.subtitles import words


@dataclass(frozen=True)
class TimedSource(EditSource):
    # Filtering the enumeration would silently renumber every later vN.
    excluded: frozenset[Observation] = frozenset()

    def edit_interval(self, interval):
        if isinstance(interval, Observation) and interval in self.excluded:
            return None
        return super().edit_interval(interval)


def _cluster(source, lines):
    notes = sorted(source.observations, key=lambda r: r.start_ms)
    low, high = source.video_presentation.start_ms, source.video_presentation.end_ms
    duration = high - low
    if len(notes) < 4 or duration < 20000:
        return False
    last = notes[-1]
    if last.start_ms - low > duration / 5:
        return False
    # A single catch-all interval can make a compressed sequence look full length.
    typical = median(n.end_ms - n.start_ms for n in notes[:-1])
    trailing = last.end_ms - last.start_ms >= max(5 * typical, duration * .65)
    compact = notes[:-1] if trailing else notes
    if max(n.end_ms for n in compact) - low > duration / 4:
        return False
    if sum(n.end_ms - n.start_ms for n in compact) < (
        max(n.end_ms for n in compact) - compact[0].start_ms
    ) * .65:
        return False
    later = sum(r.start_ms > low + duration / 2 for r in lines)
    return later >= 2 or trailing or (len(notes) >= 6 and typical < 2000)


def _phrases(text):
    parts = words(text)
    return {parts[i:i + 5] for i in range(len(parts) - 4)
            if sum(len(t) >= 4 for t in parts[i:i + 5]) >= 2}


def _clock_witnesses(source, lines):
    """Independent rare terms are a clock diagnostic, never an action label."""
    def unique(texts):
        positions = defaultdict(set)
        for i, text in enumerate(texts):
            for term in re.findall(r"[a-z]{5,}", text.lower()):
                positions[term].add(i)
        return {k: next(iter(v)) for k, v in positions.items() if len(v) == 1}

    visual = unique(n.description for n in source.observations)
    speech = unique(r.text for r in lines)
    hits = defaultdict(set)
    for token in visual.keys() & speech.keys():
        hits[visual[token]].add(speech[token])
    result = []
    for i, rows in sorted(hits.items()):
        note = source.observations[i]
        at = int(median(lines[n].start_ms for n in rows))
        result.append({
            "visual_id": observation_id(source.episode.episode_id, i + 1),
            "utterances": [lines[n].utterance_id for n in sorted(rows)],
            "speech_start_ms": at, "later_by_ms": at - note.end_ms,
        })
    return result


def audit_timing(sources, dialogue=()):
    """A wrong visual time cannot be fixed by multiplying a timestamp.

    Fall back to independently timed ASR. A unique quote may locate a spoken
    line but does not establish that the described action occurred there.
    """
    views, report = [], {}
    for source in sources:
        ep = source.episode.episode_id
        speech = source.transcript
        lines = list(speech.utterances) if speech and speech.trustworthy else []
        tracks = [r for r in dialogue if r.episode_id == ep and "subtitle_track" in r.sources
                  and r.alignment != "conflict"]
        witnesses = _clock_witnesses(source, lines)
        late = sum(row["later_by_ms"] > 5000 for row in witnesses)
        systematic = len(witnesses) >= 3 and late >= .75 * len(witnesses)
        clustered = _cluster(source, lines or tracks)
        phrases = [(line, _phrases(line.text)) for line in lines]
        muted, reasons = set(), {}
        for number, note in enumerate(source.observations, 1):
            tokens = _phrases(note.description)
            matches = [r for r, keys in phrases if not keys.isdisjoint(tokens)]
            conflict = len(matches) == 1 and (
                matches[0].end_ms + 3000 < note.start_ms or note.end_ms + 3000 < matches[0].start_ms
            )
            if not (clustered or systematic or conflict):
                continue
            muted.add(note)
            reasons[observation_id(ep, number)] = {
                "reason": "compressed_clock" if clustered else (
                    "speech_clock_conflict" if systematic else "quote_time_conflict"
                ),
                "raw_ms": [note.start_ms, note.end_ms],
                "speech_id": f"{ep}:{matches[0].utterance_id}" if conflict else None,
            }
        report[ep] = {
            "excluded": reasons, "visual_count": len(source.observations),
            "clock_witnesses": witnesses, "late_witnesses": late,
            "timed_dialogue": len(lines), "duration_ms": source.video_presentation.end_ms
            - source.video_presentation.start_ms,
        }
        if muted:
            source = TimedSource(**{f.name: getattr(source, f.name) for f in fields(EditSource)},
                                 excluded=frozenset(muted))
        views.append(source)
    return tuple(views), report
