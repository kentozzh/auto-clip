"""Offline, one-time migration retaining exactly the already-present finished MP4s."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import sqlite3
import stat
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from auto_clip.jobs.exports import clip_filename, drama_title
from auto_clip.models import InputBundle


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signature(path: Path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and path.resolve(strict=True) == path
            and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            f"Unexpected file or link: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def directory(path: Path):
    require(path.resolve() == path and path.is_dir() and not (
        getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ), f"Unexpected directory or link: {path}")
    return path


def inventory(finished: Path):
    def raise_error(error):
        raise error

    paths = set()
    for root, dirs, files in os.walk(directory(finished), onerror=raise_error):
        for name in dirs:
            directory(Path(root) / name)
        for name in files:
            path = Path(root) / name
            if path.suffix.lower() == ".mp4":
                signature(path)
                paths.add(path)
    return paths


@dataclass
class Plan:
    retained: dict = field(default_factory=dict)
    retired: dict = field(default_factory=dict)
    sidecars: dict = field(default_factory=dict)
    erase: dict = field(default_factory=dict)
    checked: dict = field(default_factory=dict)
    hashes: dict = field(default_factory=dict)
    prune: set = field(default_factory=set)
    other_renders: list = field(default_factory=list)

    def digest(self, path):
        identity = signature(path)
        if not identity[1] or identity not in self.hashes:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            require(signature(path) == identity, f"File changed during hashing: {path}")
            if identity[1]:
                self.hashes[identity] = digest
        else:
            digest = self.hashes[identity]
        self.checked[path] = identity
        return digest

    def check(self, path, entry):
        require(signature(path)[2] == entry["size_bytes"] and self.digest(path) == entry["sha256"],
                f"Artifact differs from recorded size or hash: {path}")

    def remove(self, path):
        self.erase[path] = self.checked.get(path) or signature(path)


def idle(db):
    active = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
    require(active == 0, f"Stop or pause active work before migration ({active} queued/running)")


def read_jobs(db):
    return list(db.execute("""
        SELECT j.job_id,j.bundle_json,j.manifest_json,j.batch_id,j.epoch,f.folder,b.first_filename
        FROM jobs j LEFT JOIN delivery_folders f ON f.submission=COALESCE(j.batch_id,j.job_id)
        LEFT JOIN batches b ON b.batch_id=j.batch_id WHERE j.status='succeeded' ORDER BY j.job_id
    """))


def legacy_directory(base, job, video, canonical):
    owner = base / "deliveries" / job
    if video != canonical:
        generation = video.parent
        require(video.name == "clip.mp4" and generation.parent == owner and
                re.fullmatch(r"[0-9]+-[0-9a-f]{32}", generation.name),
                f"Invalid old delivery path for {job}: {video}")
    else:
        generation = None
    if os.path.lexists(owner):
        generations = list(directory(owner).iterdir())
        require(len(generations) <= 1 and all(
            re.fullmatch(r"[0-9]+-[0-9a-f]{32}", p.name) and directory(p)
            for p in generations), f"Unexpected delivery generations for {job}")
        if generations:
            require(generation is None or generation == generations[0], f"Conflicting generation for {job}")
            generation = generations[0]
    return generation


def inspect_job(data, finished, row, exports, archived, plan):
    job = row["job_id"]
    require(re.fullmatch("[0-9a-f]{32}", job), f"Invalid job ID {job}")
    raw = json.loads(row["manifest_json"])
    bundle = InputBundle.model_validate_json(row["bundle_json"])
    folder = row["folder"]
    require(folder and Path(folder).name == folder and folder not in (".", ".."),
            f"Missing or invalid export folder for {job}")
    title = drama_title(row["first_filename"] if row["batch_id"] else bundle.episodes[0].asset.original_name)
    final = finished / folder / clip_filename(title, bundle, raw.get("used_episode_ids"))
    require(final.resolve() == final, f"Unexpected export link: {final}")
    entries = {f["name"]: f for f in raw["files"]}
    require(raw["job_id"] == job and raw["status"] == "succeeded" and
            len(entries) == len(raw["files"]) and set(entries) in
            ({"clip.mp4"}, {"clip.mp4", "clip.srt"}), f"Invalid manifest for {job}")
    video = entries["clip.mp4"]
    require(video["sha256"] == raw["clip_hash"], f"Conflicting video hashes for {job}")
    old = Path(video["path"])
    saved = job in archived
    keep = final in exports
    require(not (keep and saved) and (keep or old != final), f"Keep-set changed for {job}")
    generation = legacy_directory(data, job, old, final)
    delivery_owner = data / "deliveries" / job
    if delivery_owner.exists():
        plan.prune.add(delivery_owner)
    already_migrated = saved or old == final
    srt = archived.get(job)
    if keep:
        require(final not in plan.retained, f"Multiple jobs claim {final}")
        plan.check(final, video)
        plan.retained[final] = (job, raw)
    if saved:
        require((srt is not None) == ("clip.srt" in entries), f"Archived subtitle mismatch for {job}")
        if srt is not None:
            require(hashlib.sha256(srt).hexdigest() == entries["clip.srt"]["sha256"]
                    and len(srt) == entries["clip.srt"]["size_bytes"], f"Damaged archive for {job}")
    for name, entry in entries.items():
        canonical = final.with_suffix(Path(name).suffix)
        expected = canonical if old == final else generation / name
        require(Path(entry["path"]) == expected, f"Invalid {name} path for {job}")
        source = generation / name if generation else None
        if source and os.path.lexists(source):
            plan.check(source, entry)
            plan.remove(source)
            if name == "clip.srt":
                srt = source.read_bytes()
                require(hashlib.sha256(srt).hexdigest() == entry["sha256"], f"Subtitle changed for {job}")
        else:
            require(already_migrated, f"Missing historical {name} for {job}")
        if keep and name == "clip.srt":
            if os.path.lexists(canonical):
                plan.check(canonical, entry)
            elif old != final:
                require(srt is not None, f"Missing formal subtitle for {job}")
                plan.sidecars[canonical] = srt
    if generation and os.path.lexists(generation):
        plan.prune.add(generation)
        names = {p.name for p in directory(generation).iterdir()}
        require(names <= {*entries, "manifest.json"}, f"Unknown files in {generation}")
        original = generation / "manifest.json"
        if "manifest.json" in names:
            signature(original)
            recorded = json.loads(original.read_bytes())
            expected = {**raw, "files": [{**f, "path": str(generation / f["name"])} for f in raw["files"]]}
            require(recorded == expected, f"Old delivery manifest differs for {job}")
            plan.remove(original)
        else:
            require(already_migrated, f"Missing old manifest for {job}")
    if keep:
        raw["files"] = [{**f, "path": str(final.with_suffix(Path(f["name"]).suffix))} for f in raw["files"]]
        sidecar = final.with_suffix(".json")
        if os.path.lexists(sidecar):
            signature(sidecar)
            require(json.loads(sidecar.read_bytes()) == raw, f"Conflicting export manifest: {sidecar}")
            plan.checked[sidecar] = signature(sidecar)
        elif old != final:
            plan.sidecars[sidecar] = json.dumps(raw, ensure_ascii=False, indent=2).encode("utf-8")
    else:
        plan.retired[job] = srt
    inspect_work(data / "work" / job, entries, plan)


def inspect_work(owner, entries, plan):
    renders = owner / "renders"
    if os.path.lexists(renders):
        plan.prune.add(renders)
        for path in directory(renders).iterdir():
            if not re.fullmatch(r"candidate-[0-9a-f]{24}-attempt-[0-9]+\.mp4", path.name):
                continue
            video = entries["clip.mp4"]
            if signature(path)[2] == video["size_bytes"] and plan.digest(path) == video["sha256"]:
                plan.remove(path)
            else:
                plan.other_renders.append(str(path))
    subtitles = owner / "subtitles"
    if "clip.srt" in entries and os.path.lexists(subtitles):
        expected = entries["clip.srt"]
        for epoch in directory(subtitles).iterdir():
            if epoch.name.isdigit():
                plan.prune.add(epoch)
                for path in directory(epoch).iterdir():
                    if (re.fullmatch(r"candidate-[0-9a-f]{24}-v[0-9]+\.srt", path.name)
                            and signature(path)[2] == expected["size_bytes"]
                            and plan.digest(path) == expected["sha256"]):
                        plan.remove(path)


def install(path, content):
    with NamedTemporaryFile(dir=path.parent, prefix=".historical-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def remove_empty(root, path):
    while path != root and path.is_relative_to(root):
        try:
            directory(path).rmdir()
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
            break
        path = path.parent


def migrate(data_dir: Path, expect_keep: int, expect_succeeded: int, *, apply=False, keep_sha256=None):
    data = directory(Path(data_dir).absolute())
    finished = (data.parent if data.name == "data" else data) / "成片"
    database = data / "jobs.sqlite3"
    signature(database)
    with closing(sqlite3.connect(database.as_uri() + ("?mode=rw" if apply else "?mode=ro"),
                                 uri=True, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
        idle(db)
        total_jobs = db.execute("SELECT COUNT(*),MAX(rowid) FROM jobs").fetchone()
        rows = read_jobs(db)
        require(len(rows) == expect_succeeded, f"Expected {expect_succeeded} successes, found {len(rows)}")
        exports = inventory(finished)
        require(len(exports) == expect_keep, f"Expected {expect_keep} finished MP4s, found {len(exports)}")
        archived = dict(db.execute("SELECT job_id,subtitle FROM retired_deliveries")) if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retired_deliveries'"
        ).fetchone() else {}
        plan = Plan()
        for row in rows:
            inspect_job(data, finished, row, exports, archived, plan)
        require(set(plan.retained) == exports, "An existing finished MP4 has no matching successful job")
        records = sorted((p.relative_to(finished).as_posix(), j, raw["clip_hash"])
                         for p, (j, raw) in plan.retained.items())
        digest = hashlib.sha256(json.dumps(records, ensure_ascii=False).encode()).hexdigest()
        report = {"retained": len(records), "retired": len(plan.retired), "keep_sha256": digest,
                  "files_to_remove": len(plan.erase), "other_renders": plan.other_renders}
        if not apply:
            return report
        require(digest == keep_sha256, "Keep-set fingerprint differs from the approved dry run")
        def verify_snapshot():
            require(inventory(finished) == exports, "Export inventory changed")
            for path, original in (plan.checked | plan.erase).items():
                require(signature(path) == original, f"File changed after preflight: {path}")

        verify_snapshot()
        db.execute("CREATE TABLE IF NOT EXISTS retired_deliveries(job_id TEXT PRIMARY KEY,subtitle BLOB)")
        for path, content in plan.sidecars.items():
            install(path, content)
            plan.checked[path] = signature(path)
        for job, raw in plan.retained.values():
            db.execute("UPDATE jobs SET manifest_json=? WHERE job_id=?", (json.dumps(raw, ensure_ascii=False), job))
        db.executemany("INSERT OR IGNORE INTO retired_deliveries VALUES(?,?)", plan.retired.items())
        db.commit()  # Formal records and subtitle bytes must be durable before unlinking anything.
        db.execute("BEGIN IMMEDIATE")
        idle(db)
        require(tuple(total_jobs) == tuple(db.execute("SELECT COUNT(*),MAX(rowid) FROM jobs").fetchone()),
                "Job inventory changed during migration")
        verify_snapshot()
        for path, original in plan.erase.items():
            require(signature(path) == original, f"File changed before deletion: {path}")
            path.unlink()
        for path in sorted(plan.prune, key=lambda p: -len(p.parts)):
            if path.exists():
                root = data / ("deliveries" if path.is_relative_to(data / "deliveries") else "work")
                remove_empty(root, path)
        db.commit()
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--expect-keep", required=True, type=int)
    parser.add_argument("--expect-succeeded", required=True, type=int)
    parser.add_argument("--keep-sha256")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(migrate(args.data_dir, args.expect_keep, args.expect_succeeded,
                             apply=args.apply, keep_sha256=args.keep_sha256), ensure_ascii=False))
