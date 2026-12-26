"""Reconcile managed upload paths with historical job manifests."""

from __future__ import annotations

import json
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from auto_clip.jobs.input_cleanup import ACTIVE_INPUT_SCOPES
from auto_clip.jobs.input_storage import inspect_input, is_managed_input, share_inputs

if TYPE_CHECKING:
    from auto_clip.jobs.store import JobStore


@dataclass
class BackfillResult:
    files: int = 0
    linked: int = 0
    reclaimed_bytes: int = 0
    issues: list[str] = field(default_factory=list)


def _check_plain(path: Path, *, directory: bool) -> None:
    info = path.lstat()
    mode_check = stat.S_ISDIR if directory else stat.S_ISREG
    if not mode_check(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Unexpected file type at {path}")


def check_backfill_root(root: Path) -> None:
    # Check before opening JobStore, which normally creates missing directories.
    _check_plain(root, directory=True)
    _check_plain(root / "inputs", directory=True)
    _check_plain(root / "jobs.sqlite3", directory=False)


def _expectations(
    store: JobStore, issues: list[str],
) -> tuple[dict[Path, tuple[str, int] | None], set[Path]]:
    expected: dict[Path, tuple[str, int] | None] = {}
    required = set()
    with store._db() as db:
        for job, raw, active in db.execute(
            f"SELECT job_id,bundle_json,COALESCE(batch_id,job_id) IN ({ACTIVE_INPUT_SCOPES}) FROM jobs"
        ):
            try:
                episodes = json.loads(raw)["episodes"]
                if not isinstance(episodes, list) or not episodes:
                    raise ValueError("expected a nonempty episode list")
            except (ValueError, KeyError, TypeError) as error:
                issues.append(f"Job {job}: invalid bundle: {error}")
                continue
            for episode in episodes:
                try:
                    asset = episode["asset"]
                    path = Path(asset["path"])
                    if not is_managed_input(store.root / "inputs", path):
                        raise ValueError(f"unmanaged input path {path}")
                except (ValueError, KeyError, TypeError) as error:
                    issues.append(f"Job {job}: invalid input: {error}")
                    continue
                if active:
                    required.add(path)
                try:
                    digest, size = asset["sha256"], asset["size_bytes"]
                    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                        raise ValueError("invalid SHA-256")
                    if type(size) is not int or size <= 0:
                        raise ValueError("invalid size")
                    if path in expected and expected[path] != (digest, size):
                        raise ValueError("conflicting metadata")
                except (ValueError, KeyError) as error:
                    expected[path] = None
                    issues.append(f"Job {job}: {path}: {error}")
                else:
                    expected[path] = (digest, size)
    return expected, required


def backfill_inputs(store: JobStore) -> BackfillResult:
    inputs = store.root / "inputs"
    result = BackfillResult()
    expected, required = _expectations(store, result.issues)
    _check_plain(inputs, directory=True)
    for folder in inputs.iterdir():
        if not re.fullmatch(r"[0-9a-f]{64}", folder.name):
            continue
        try:
            _check_plain(folder, directory=True)
            paths = sorted(folder.iterdir())
        except (OSError, ValueError) as error:
            result.issues.append(f"{folder}: {error}")
            continue
        for path in paths:
            if not is_managed_input(inputs, path):
                continue
            recorded = path in expected
            identity = expected.pop(path, None)
            try:
                _check_plain(path, directory=False)
                result.files += 1
                if recorded and identity is None:
                    continue  # Invalid or conflicting assertions already reported above.
                if identity is None:
                    identity = inspect_input(inputs, path)
                    if identity[1] == 0:
                        raise ValueError("empty input")
                shared = share_inputs(store, [(path, *identity)])
            except (OSError, ValueError) as error:
                result.issues.append(f"{path}: {error}")
                continue
            result.linked += shared.linked
            result.reclaimed_bytes += shared.reclaimed_bytes
            result.issues.extend(f"{p}: {reason}" for p, reason in shared.deferred.items())
    result.issues.extend(f"Recorded input not found in scan: {path}" for path in expected
                         if path in required)
    return result
