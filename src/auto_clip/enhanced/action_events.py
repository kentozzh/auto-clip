"""Bind motion to decoded PTS. Dialogue only bounds the search, never labels a frame."""

from itertools import pairwise
from math import hypot

import cv2

from auto_clip.enhanced.narrative import _placed
from auto_clip.media.timeline import MediaError


def _burst(frames):
    """Reject cuts, pans, repeated frames and isolated foreground spikes."""
    best = None
    run = []
    for f in frames:
        at = f["at"]
        if (f["correlation"] < .6 or f["features"] < 12 or f["moving"] > .86
                or hypot(f["dx"], f["dy"]) > 5 or run and not 0 < at - run[-1]["at"] <= 100):
            run = []
            continue
        if f["residual"] < 1.5 or f["moving"] < .16:
            continue
        run.append(f)
        run = [v for v in run if at - v["at"] <= 440]
        if len(run) < 4 or at - run[0]["at"] < 160:
            continue
        peak = max(run, key=lambda v: v["residual"])
        if peak is run[-1]:
            continue
        if peak["residual"] < 2.5:
            continue
        score = sum(min(6, v["residual"]) * v["moving"] for v in run)
        if best is None or score > best[0]:
            best = score, {"start_ms": run[0]["at"], "peak_ms": peak["at"], "end_ms": at,
                           "frames": [v["at"] for v in run], "residual": round(peak["residual"], 3)}
    return best[1] if best else None


def _windows(m, groups):
    for g in groups:
        if not g.get("multimodal"):
            continue
        refs = g["dialogue_ids"]
        if len(refs) < 3:
            continue
        if g["kind"] == "confrontation":
            left, right = refs[1:3]
        elif g["kind"] == "distress":
            left, right = refs[:2]
        else:
            continue
        ep = left.rsplit(":", 1)[0]
        a, b = m.lines[left][1], m.lines[right][0]
        if (right.rsplit(":", 1)[0] == ep and 500 <= b - a <= 4500
                and not any(m.lines[k][0] < b and a < m.lines[k][1] for k in m.bounds.dialogue[ep])):
            yield ep, a, b, g["kind"], [left, right]


def locate(plan, sources, planner, groups, deadline):
    """Bound work to short, grounded intervals on the winning plan."""
    from auto_clip.enhanced import motion

    parts = plan.render_map.segments
    origin = {s.episode.episode_id: s for s in sources}
    events, edges, skipped = [], [], []
    seen = _placed(planner, plan)
    for ep, a, b, label, refs in list(_windows(planner, groups))[:4]:
        if not seen.issuperset(refs):
            continue
        try:
            window = _burst(motion.measure(origin[ep], a, b, deadline))
        except (OSError, ValueError, ArithmeticError, RuntimeError, cv2.error) as exc:
            if isinstance(exc, MediaError) and exc.code in {"input_invalid", "source_identity_changed"}:
                raise
            skipped.append({"episode": ep, "reason": type(exc).__name__})
            continue
        if window:
            events.append(window | {"episode": ep, "source_hash": origin[ep].episode.asset.sha256,
                                    "kind": label, "refs": refs, "search_ms": [a, b]})

    # Detect short outgoing shots cut during a new movement. The caller
    # must separately validate word boundaries and available roll before use.
    for i, (part, following) in enumerate(pairwise(parts)):
        ep, edge = part.episode_id, part.source_end_ms
        if ep != following.episode_id or following.source_start_ms - edge < 1500:
            continue
        if not any(g.get("sound_supported") and any(
            k.startswith(ep + ":") and 0 < edge - planner.lines[k][1] < 18000
            for k in g["dialogue_ids"]) for g in groups):
            continue
        sample = motion.probe(origin[ep], edge, deadline)
        edges.append(sample | {"episode": ep, "index": i, "edge_ms": edge, "source_hash": part.source_hash})
        if len(edges) >= 5:
            break
    return {"events": events, "edges": edges, "skipped": skipped}


def bind(decision, audit, transitions):
    """Attach only measured, fully retained windows to the persisted decision."""
    from auto_clip.enhanced.contracts import MotionCue

    if not decision.changed_segments:
        return decision
    parts = decision.selected.plan.render_map.segments
    applied = {j["after_segment"] - 1: j["motion_release"]["release_ms"]
               for j in transitions.get("joins", ()) if "motion_release" in j}
    cues = []
    for row in audit.get("events", ()):
        if any(p.episode_id == row["episode"] and p.source_hash == row["source_hash"]
               and p.source_start_ms <= row["start_ms"] and row["end_ms"] <= p.source_end_ms for p in parts):
            cues.append(MotionCue(episode_id=row["episode"], source_hash=row["source_hash"], kind=row["kind"],
                                  start_ms=row["start_ms"], end_ms=row["end_ms"], peak_ms=row["peak_ms"]))
    if transitions.get("status") == "applied":
        for row in audit.get("edges", ()):
            if row["status"] != "confirmed" or applied.get(row["index"]) != row["release_ms"]:
                continue
            part = parts[row["index"]]
            if (part.source_hash != row["source_hash"] or part.episode_id != row["episode"]
                    or part.source_end_ms != row["release_ms"] or part.source_start_ms > row["start_ms"]):
                raise ValueError("Incorrect motion bounds")
            cues.append(MotionCue(episode_id=row["episode"], source_hash=row["source_hash"], kind="impact",
                                  start_ms=row["start_ms"], end_ms=row["release_ms"],
                                  peak_ms=row["peak_ms"], sound_ms=row["sound_ms"]))
    return decision.model_copy(update={"motion": tuple(cues)})
