"""Build navigable, time-local evidence groups without changing legal anchor IDs."""

from auto_clip.editing.output_first import _planning_evidence
from auto_clip.enhanced.contracts import SceneUnit


def build_scenes(sources, dialogue=(), confirmed=()):
    scenes = []
    for source in sources:
        evidence = _planning_evidence(source)
        ep = evidence["episode_id"]
        bounds = evidence["cut_bounds"]
        rows = [(a, b, "speech", key, "") for key, a, b, _ in evidence["dialogue"]]
        for note in (*evidence["observations"], *evidence["scene_context"]):
            rows.append((note["start_ms"], note["end_ms"], "picture",
                         note.get("evidence_id", ""), note["description"]))
        rows.extend((line.start_ms, line.end_ms, "caption", "", line.text)
                    for line in dialogue if line.episode_id == ep and not line.selectable
                    and line.alignment != "conflict")
        groups = []
        end = 0
        for row in sorted(rows):
            start, stop = row[:2]
            if (not groups or start - end >= 3000 or start - groups[-1][0][0] >= 20000
                    or (row[2] == "picture" and start - groups[-1][0][0] >= 8000)):
                groups.append([])
                end = 0
            groups[-1].append(row)
            end = max(end, stop)
        for num, group in enumerate(groups, 1):
            keys = tuple(k for _, _, _, k, _ in group if k in bounds)
            scenes.append(SceneUnit(
                episode_id=ep, scene_id=f"{ep}:s{num:03d}",
                start_ms=group[0][0], end_ms=max(row[1] for row in group),
                dialogue_ids=tuple(k for _, _, kind, k, _ in group if kind == "speech" and k in bounds),
                visual_ids=tuple(k for _, _, kind, k, _ in group if kind == "picture" and k in bounds),
                caption_confirmed_ids=tuple(k for k in keys if k in confirmed),
                entry_ids=tuple(k for k in keys if bounds[k][2]), exit_ids=keys,
                context=tuple(f"{kind}: {text}" for _, _, kind, k, text in group if not k and text),
            ))
    return tuple(scenes)
