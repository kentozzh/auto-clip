"""Locate spoken cues from quarantined descriptions without reviving their clocks."""

import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass

from auto_clip.editing.output_first import _planning_evidence
from auto_clip.editing.output_first_story import observation_id
from auto_clip.enhanced.subtitles import words

# A shared name, pronoun or generic verb alone says little about a scene.
_STOP = frozenset({
    "about", "after", "again", "against", "alone", "also", "and", "another", "are", "around",
    "asks", "back", "because", "before", "being", "between", "could", "did", "does", "doing",
    "down", "during", "even", "finds", "first", "for", "from", "get", "getting", "gives",
    "has", "have", "having", "her", "here", "him", "himself", "his", "how", "into", "just",
    "later", "man", "more", "never", "now", "off", "one", "only", "other", "out", "over",
    "says", "scene", "she", "shows", "some", "someone", "still", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "through", "time", "too", "until",
    "very", "was", "were", "what", "when", "where", "which", "while", "who", "will", "with",
    "woman", "would", "you", "your",
})
_FORMS = {
    "children": "kid",
    "kids": "kid",
    "touches": "touch",
    "stolen": "steal",
    "lost": "lose",
    "loses": "lose",
    "quitting": "quit",
    "cooking": "cook",
    "trying": "try",
    "doors": "door",
    "leaving": "leave",
    "working": "work",
}


def _terms(text):
    return {_FORMS.get(t, t) for t in words(text) if len(t) >= 3 and t not in _STOP}


@dataclass(frozen=True)
class Cue:
    visual: str
    ref: str
    start: int
    end: int
    text: str
    terms: frozenset[str]

    def samples(self):
        middle = (self.start + self.end) // 2
        if self.end - self.start < 2400:
            return [middle]
        offset = (self.end - self.start) // 4
        return [middle, middle - offset, middle + offset]


def _match(description, lines, freq):
    """Require a unique locality. A neighbouring line can disambiguate a short reply."""
    terms = _terms(description)
    ranked = []
    for i, (key, start, end, text) in enumerate(lines):
        hit = _terms(text) & terms
        if not hit or not 500 <= end - start <= 10000:
            continue
        nearby = set(hit)
        for j in (i - 1, i + 1):
            if 0 <= j < len(lines):
                _, lo, hi, other = lines[j]
                if max(start, lo) - min(end, hi) <= 2500 and max(end, hi) - min(start, lo) <= 8500:
                    nearby.update(_terms(other) & terms)
        if len(nearby) < 2:
            continue
        # A recurring single term cannot identify a point even with nearby context.
        if len(hit) < 2 and not any(freq[t] == 1 for t in hit):
            continue
        weight = (len(hit), len(nearby), sum(freq[t] == 1 for t in hit))
        ranked.append((weight, i, frozenset(hit)))
    if not ranked:
        return None
    weight, index, hits = max(ranked, key=lambda row: row[0])
    if any(j != index and w == weight and (abs(j - index) > 1 or h == hits) for w, j, h in ranked):
        return None
    return (*lines[index], hits)


def _cues(source, audit):
    muted = getattr(source, "excluded", ())
    if not muted:
        return []
    ep = source.episode.episode_id
    evidence = _planning_evidence(source)
    lines = [line for line in evidence["dialogue"] if line[0] in evidence["cut_bounds"]]
    freq = Counter(t for *_, text in lines for t in _terms(text))
    cues = []
    for n, note in enumerate(source.observations, 1):
        if note not in muted:
            continue
        key = observation_id(ep, n)
        row = audit[key] = {"raw_ms": [note.start_ms, note.end_ms], "status": "no_unique_cue"}
        match = _match(note.description, lines, freq)
        if match:
            cue = Cue(key, *match)
            cues.append(cue)
            row.update(
                status="unconfirmed",
                dialogue_id=cue.ref,
                terms=sorted(cue.terms),
                speech_ms=[cue.start, cue.end],
            )
    # A later recap can repeat details of an earlier event. Do not place an
    # earlier note at that recap if it would cross a following speech cue.
    ordered = []
    for i, cue in enumerate(cues):
        if any(cue.end > other.start for other in cues[i + 1 :]) or any(
            cue.ref == other.ref for other in cues[:i]
        ):
            audit[cue.visual]["status"] = "order_conflict"
        else:
            ordered.append(cue)
    return ordered


def _agrees(cue, caption):
    # Partial hard subtitles are normal. Require a consecutive word pair and
    # a distinctive term from this description, not just common function words.
    heard = words(cue.text)
    seen = words(caption)
    common = _terms(caption) & cue.terms
    pairs = set(itertools.pairwise(heard))
    return bool(
        common
        and any(
            (a, b) in pairs and _terms(a + " " + b) & common for a, b in itertools.pairwise(seen)
        )
    )


def _confirm(cue, tracks, row):
    overlaps = [t for t in tracks if t.start_ms < cue.end and cue.start < t.end_ms]
    if any(t.alignment == "conflict" for t in overlaps):
        row.update(status="subtitle_conflict")
        return True
    for t in overlaps:
        if t.alignment == "consistent" and _agrees(cue, t.text):
            row.update(
                status="confirmed",
                origin="subtitle_track",
                caption_ms=[t.start_ms, t.end_ms],
                caption=t.text,
            )
            return True
    return False


def locate(sources, dialogue, *, deadline_at, cache=None, lease=None):
    """Report raw clocks and independent support separately. Only uN is selectable."""
    from auto_clip.enhanced.frame_ocr import read_frames

    audit, targets, pending = {}, [], defaultdict(list)
    for source in sources:
        ep = source.episode.episode_id
        tracks = [t for t in dialogue if ep == t.episode_id and "subtitle_track" in t.sources]
        for cue in _cues(source, audit):
            if not _confirm(cue, tracks, audit[cue.visual]):
                pending[ep].append(cue)
    # First give every cue a midpoint, then seek additional subtitle fragments.
    for n in range(3):
        for ep, cues in pending.items():
            for cue in cues:
                points = cue.samples()
                if n < len(points) and sum(k == ep for k, _ in targets) < 12:
                    targets.append((ep, points[n]))
    frames = (
        read_frames(
            sources,
            tuple(dict.fromkeys(targets))[:48],
            deadline_at=deadline_at,
            cache=cache,
            lease=lease,
        )
        if targets
        else {}
    )
    for ep, cues in pending.items():
        for cue in cues:
            row = audit[cue.visual]
            row["status"] = "no_frame"
            for ms in cue.samples():
                if (ep, ms) not in frames:
                    continue
                at, lines = frames[ep, ms]
                if not cue.start <= at < cue.end or abs(ms - at) > 160:
                    continue
                row.setdefault("frames_ms", []).append(at)
                row["status"] = "no_caption_match"
                good = [(text, score) for text, score in lines if score >= 0.9]
                caption = " ".join(text for text, _ in good)
                if _agrees(cue, caption):
                    row.update(
                        status="confirmed",
                        origin="local_ocr",
                        pts_ms=at,
                        confidence=min(score for _, score in good),
                        caption=caption,
                    )
                    break
    return audit


def confirmed_ids(audit):
    return tuple(r["dialogue_id"] for r in audit.values() if r["status"] == "confirmed")


def retained_ids(plan, sources, ids):
    if not ids:
        return ()
    spans = {
        k: (s.episode.episode_id, a, b)
        for s in sources
        for k, a, b, _ in _planning_evidence(s)["dialogue"]
        if k in ids
    }
    return tuple(
        k
        for k, (ep, a, b) in spans.items()
        if any(
            ep == p.episode_id and p.source_start_ms <= a and b <= p.source_end_ms
            for p in plan.render_map.segments
        )
    )
