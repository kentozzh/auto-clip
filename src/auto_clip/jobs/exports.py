"""Readable names for published videos, derived from original upload metadata."""

import re
from pathlib import Path, PureWindowsPath

from auto_clip.models import InputBundle

_EPISODE = (r"(?:第\s*[\d〇零一二两三四五六七八九十百千]+\s*[集话話回]"
            r"|(?:s\d+\s*)?e(?:p(?:isode)?)?[\s._-]*\d+)")
_SUFFIX = re.compile(rf"(?:(?<![a-z]){_EPISODE}|(?:^|[\s._-])\d+)[\s)）】\]]*$", re.IGNORECASE)
_PREFIX = re.compile(rf"^[\s(（【\[]*{_EPISODE}[\s._—–)）】\]-]+", re.IGNORECASE)


def drama_title(original_name: str) -> str:
    stem = Path(original_name.replace("\\", "/")).stem
    title = _SUFFIX.sub("", stem)
    if title == stem:
        title = _PREFIX.sub("", stem)
    title = title.rstrip(" ._-[（(【—–")
    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title).strip(" .") or "未命名剧"
    if PureWindowsPath(title).is_reserved():
        title = "_" + title
    return title[:80].rstrip(" .")


def clip_filename(title: str, bundle: InputBundle, used_ids: tuple[str, ...] | None) -> str:
    submitted = [episode.episode_index for episode in bundle.episodes]
    used = [ep.episode_index for ep in bundle.episodes if ep.episode_id in (used_ids or ())]
    window = f"{submitted[0]}-{submitted[-1]}"
    if not used:
        return f"{title}（提交第{window}集）.mp4"
    span = str(used[0]) if len(used) == 1 else f"{used[0]}-{used[-1]}"
    suffix = "" if span == window else f"（提交第{window}集）"
    return f"{title}第{span}集{suffix}.mp4"
