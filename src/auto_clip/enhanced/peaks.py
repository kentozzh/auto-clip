"""Find escalation and distress in retained dialogue. Sound supports, never defines, the event."""

import re

import numpy as np

from auto_clip.enhanced.audio_samples import _pcm
from auto_clip.enhanced.narrative import _placed
from auto_clip.media.timeline import MediaError, fraction

_WARNING = re.compile(r"\byou\b.*\b(?:die|regret|pay for|dead)\b", re.IGNORECASE)
_HELP = re.compile(r"^(?:help|help me|somebody help)[!.]*$", re.IGNORECASE)
_TRAPPED = re.compile(r"\b(?:locked|trapped|can['’]t get out)\b", re.IGNORECASE)


def _events(planner, seen):
    for chain in planner.continuity.local:
        if chain.kind != "escalation" or not seen.issuperset(chain.refs):
            continue
        end = chain.refs[-1]
        ep = end.rsplit(":", 1)[0]
        warning = next((k for k in planner.bounds.dialogue[ep]
                        if k in seen and 0 < planner.lines[k][0] - planner.lines[end][1] <= 30000
                        and _WARNING.search(planner.lines[k][2])), None)
        yield "confrontation", (*chain.refs, warning) if warning else chain.refs
    for keys in planner.bounds.dialogue.values():
        for i, key in enumerate(keys):
            if i < 2 or key not in seen or not _HELP.fullmatch(planner.lines[key][2].strip()):
                continue
            lead = keys[i - 2:i]
            if not all(k in seen and "?" in planner.lines[k][2] for k in lead):
                continue
            locked = next((k for k in keys[i + 1:i + 5] if k in seen and _TRAPPED.search(planner.lines[k][2])), None)
            if locked and planner.lines[locked][1] - planner.lines[lead[0]][0] <= 16000:
                yield "distress", (*lead, key, locked)


def _contrast(pcm, intervals, measure):
    """Voice-band energy in 25 ms frames relative to local non-transcribed background."""
    frames = pcm[:len(pcm) // 200 * 200].reshape(-1, 200)
    if len(frames) < 10 or not np.isfinite(frames).all():
        return {}
    energy = np.abs(np.fft.rfft(frames * np.hanning(200)))[:, 8:83] ** 2
    db = 10 * np.log10(energy.sum(axis=1) + 1e-12)
    center = np.arange(len(db)) * 25 + 12.5
    background = np.ones(len(db), dtype=bool)
    for a, b in intervals.values():
        background[max(0, a // 25):(b + 24) // 25] = False
    values = {}
    for key in sorted(measure):
        a, b = intervals[key]
        speech = db[(center >= a) & (center < b)]
        reference = db[background & (center >= a - 3500) & (center < b + 3500)]
        if len(speech) >= 4 and len(reference) >= 8 and np.max(speech) > -40:
            values[key] = round(float(np.percentile(speech, 75) - np.median(reference)), 2)
    return values


def _measure(source, keys, planner, deadline):
    episode = source.episode.episode_id
    times = {k: planner.lines[k][:2] for k in planner.bounds.dialogue[episode]}
    end = max(b for _, b in times.values())
    if not deadline or end > 300000:
        return {}
    pcm = _pcm(source.episode.asset.path, fraction(source.timeline.common_origin), end, deadline)
    return _contrast(pcm, times, keys) if pcm is not None else {}


def detect(decision, sources, planner, audit, *, deadline=None, frozen=None):
    if not planner or not decision.changed_segments:
        return decision
    seen = _placed(planner, decision.selected.plan)
    events = list(dict.fromkeys(_events(planner, seen)))
    readings = audit["sound"] = {}
    for s in sources:
        ep = s.episode.episode_id
        keys = {k for _, refs in events for k in refs if k.startswith(ep + ":")}
        if not keys:
            continue
        if frozen is not None:
            readings.update({k: v for k, v in frozen["sound"].items() if k in keys})
            continue
        try:
            readings.update(_measure(s, keys, planner, deadline))
        except (OSError, ValueError, RuntimeError, MediaError, IndexError, KeyError, TypeError) as error:
            audit.setdefault("unavailable", {})[ep] = type(error).__name__

    reviewed = set(decision.review_ids)
    groups = audit["groups"] = []
    for kind, refs in events:
        # A loud short cry alone could be a music accent, and a quiet response
        # can be essential. Require support from at least two substantive lines.
        strong = [k for k in refs if readings.get(k, 0) >= 6
                  and planner.lines[k][1] - planner.lines[k][0] >= 200]
        corroborated = len(strong) >= 2
        groups.append({"kind": kind, "dialogue_ids": list(refs), "strong_lines": strong,
                       "sound_supported": corroborated})
        if corroborated:
            reviewed.update(refs)
    return decision.model_copy(update={"review_ids": tuple(sorted(reviewed))})


def adjust(targets, runs, groups):
    for g in groups:
        if not g["sound_supported"]:
            continue
        refs = g["dialogue_ids"]
        for i, run in enumerate(runs):
            if not run:
                continue
            if g["kind"] == "confrontation" and run[-1] == refs[-1] and i + 1 < len(runs):
                targets[i] = {"beat": "peak_release", "target_ms": 640 if g.get("multimodal") else 560,
                              "dialogue_ids": refs}
            if g["kind"] == "distress" and i and run[0] == refs[0]:
                targets[i - 1] = {"beat": "distress_entry", "target_ms": 180 if g.get("multimodal") else 220,
                                  "dialogue_ids": refs}
