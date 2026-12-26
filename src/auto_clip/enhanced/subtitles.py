"""Read dialogue tracks on the *same* source PTS axis used by the compiler."""

import json
import re
from collections import Counter

from auto_clip.media.timeline import MediaError, fraction, run_tool

_TIMES = re.compile(r"(\d+:\d+:\d+,\d+) --> (\d+:\d+:\d+,\d+).*?\n(.+)", re.DOTALL)


def _millis(value):
    h, m, s, ms = map(int, re.split("[:,.]", value))
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def words(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def drifted(lines, speech):
    """Repeated lines are too ambiguous to establish a systematic clock error."""
    def unique(rows):
        pairs = [(words(text), ms) for ms, _, text in rows]
        counts = Counter(k for k, _ in pairs)
        return {k: ms for k, ms in pairs if counts[k] == 1 and len(k) >= 3}

    track, original = unique(lines), unique(speech)
    shifts = [track[key] - original[key] for key in track.keys() & original.keys()]
    return len(shifts) >= 2 and (min(shifts) > 1500 or max(shifts) < -1500)


def track(source, deadline_at):
    path = str(source.episode.asset.path.resolve())
    probe = json.loads(run_tool([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-select_streams", "s", "-show_entries", "stream=index:stream_tags=language,title",
        "-of", "json", path,
    ], deadline_at))
    origin = round(fraction(source.timeline.common_origin) * 1000)
    bounds = source.video_presentation
    for stream in probe.get("streams", []):
        tags = stream.get("tags", {})
        if tags.get("language", "und").lower() not in ("en", "eng", "und"):
            continue
        if re.search("commentary|signs only|forced only", tags.get("title", ""), re.IGNORECASE):
            continue
        try:
            srt = run_tool([
                "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                "-copyts", "-i", path, "-map", f"0:{stream['index']}",
                "-c:s", "srt", "-f", "srt", "pipe:1",
            ], deadline_at)
        except (MediaError, UnicodeError):
            continue
        lines = []
        for block in re.split(r"\n\s*\n", srt.replace("\r", "").strip()):
            if match := _TIMES.search(block):
                start, end = (_millis(value) - origin for value in match.groups()[:2])
                text = " ".join(re.sub(r"<[^>]+>|\{[^}]*\}", "", match[3]).split())
                if not text or len(text) > 512 or not 0 < end - start <= 15000:
                    continue
                start, end = max(start, bounds.start_ms), min(end, bounds.end_ms)
                if start < end:
                    lines.append((start, end, text))
        if lines:
            return sorted(set(lines))
    return []
