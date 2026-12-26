"""Local-only English OCR worker for short, explicitly disputed edit intervals."""

import hashlib
import json
import os
import sys
import time
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path


def _paths(ocr_env):
    env = Path(ocr_env or ".cache/hive-ocr").resolve()
    return [env / "Scripts" / "python.exe", *(
        env / "models" / stage / ("inference." + suffix)
        for stage in ("det", "rec") for suffix in ("pdmodel", "pdiparams")
    )]


@lru_cache(maxsize=4)
def _fingerprint(files):
    digest = hashlib.sha256(b"local-ocr-v1")
    for path, _, _ in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def model_key(ocr_env=None):
    try:
        files = []
        for path in _paths(ocr_env):
            if not path.is_file():
                return "unavailable"
            stat = path.stat()
            files.append((path, stat.st_mtime_ns, stat.st_size))
        return _fingerprint(tuple(files))
    except OSError:
        return "unavailable"


def stable_lines(frames, end):
    """Keep a run of two or more consecutive observations, excluding persistent labels."""
    samples = [
        (ms, {text.strip() for text, score in values if score >= 0.85 and text.strip()})
        for ms, values in frames
    ]
    freq = Counter(text for _, texts in samples for text in texts)
    lines = []
    for text, count in freq.items():
        if count < 2 or count >= len(samples) * 0.85 or len(text) > 512:
            continue
        first = None
        for i, (ms, texts) in enumerate([*samples, (end, set())]):
            if first is not None and (text not in texts or ms - samples[i - 1][0] > 500):
                if i - first >= 2:
                    lines.append((samples[first][0], min(ms, samples[i - 1][0] + 500), text))
                first = None
            if text in texts and first is None:
                first = i
    return sorted(lines)


def _recognize(source, start, end, deadline_at, env):
    from auto_clip.media.timeline import fraction, run_tool

    if model_key(env) == "unavailable":
        return []
    origin = fraction(source.timeline.common_origin)
    output = run_tool([
        str(_paths(env)[0]), "-I", "-B", "-W", "ignore", str(Path(__file__).resolve()),
        str(source.episode.asset.path.resolve()), str(origin), str(start), str(end),
    ], deadline_at, env=os.environ | {"GLOG_minloglevel": "2"})
    return json.loads(output.strip().splitlines()[-1])


def scan_window(source, ms, *, deadline_at, ocr_env=None):
    """Return stable OCR lines, distinguishing completed blank scans from failures."""
    from auto_clip.media.timeline import MediaError

    start = max(source.video_presentation.start_ms, ms - 3000)
    end = min(source.video_presentation.end_ms, ms + 3000)
    if start >= end:
        return None
    try:
        samples = _recognize(source, start, end, deadline_at, ocr_env)
        return stable_lines(samples, end) if samples else None
    except (MediaError, OSError, ValueError, IndexError, TypeError):
        return None


def align_window(source, lines):
    from auto_clip.enhanced.dialogue import align

    if not lines:
        return ()
    return tuple(r for r in align(source, lines, "local_ocr") if not r.selectable)


def inspect_one(source, ms, *, deadline_at, ocr_env=None):
    return align_window(source, scan_window(source, ms, deadline_at=deadline_at, ocr_env=ocr_env))


def _engine():
    """Loaded only in the isolated Paddle 2 environment. Never install or fetch weights."""
    import paddleocr
    from paddleocr.tools.infer import predict_system, utility

    models = Path(sys.prefix) / "models"
    args = utility.init_args().parse_args([])
    args.use_gpu = args.use_angle_cls = args.show_log = False
    args.cpu_threads = 2
    args.det_model_dir = str(models / "det")
    args.rec_model_dir = str(models / "rec")
    args.rec_char_dict_path = str(Path(paddleocr.__file__).parent / "ppocr/utils/en_dict.txt")
    return predict_system.TextSystem(args)


def _scan(path, entries, engine, stop):
    """One stream per episode. Decode exactly the requested native presentation points."""
    import av
    import cv2
    import numpy as np

    try:
        with av.open(path) as media:
            stream = media.streams.video[0]
            stream.thread_type = "FRAME"
            stream.thread_count = 2
            frames, previous = None, 0
            for index, stamp in entries:
                if time.time() >= stop:
                    return
                target, sample = Fraction(stamp), None
                try:
                    if frames is None or target - previous > 2:
                        media.seek(int(target / stream.time_base), stream=stream, backward=True)
                        frames = media.decode(stream)
                    for frame in frames:
                        if time.time() >= stop:
                            return
                        if frame.pts is None:
                            continue
                        at = frame.pts * frame.time_base
                        if at < target:
                            continue
                        if at != target:
                            frames = None
                            break
                        angle = getattr(frame, "rotation", 0)
                        sideways = angle % 180 != 0
                        scale = min(1, 576 / (frame.height if sideways else frame.width),
                                    1280 / max(frame.width, frame.height))
                        image = frame.reformat(
                            width=max(2, round(frame.width * scale)),
                            height=max(2, round(frame.height * scale)), format="bgr24",
                        ).to_ndarray()
                        if angle:
                            image = np.ascontiguousarray(np.rot90(image, angle // 90))
                        _, lines, _ = engine(image[len(image) // 2:], cls=False)
                        sample = [index, str(at), [(t, float(p)) for t, p in lines]]
                        break
                except (av.FFmpegError, cv2.error, ValueError, RuntimeError, OSError, IndexError,
                        TypeError, ArithmeticError):
                    frames = None
                previous = target
                yield sample
    except (av.FFmpegError, OSError, IndexError, ValueError):
        return


def _batch(tasks, stop):
    if sum(len(entries) for _, entries in tasks) > 48 or any(len(e) > 12 for _, e in tasks):
        raise ValueError("Too many frames")
    engine = _engine()
    streams = [_scan(path, entries, engine, stop) for path, entries in tasks]
    # Round robin preserves evidence from multiple episodes on a tight deadline.
    return [row for group in zip_longest(*streams) for row in group if row is not None]


def _worker(path, origin, start, end):
    import av

    if not 0 <= start < end <= start + 6000:
        raise ValueError("Invalid OCR window")
    engine = _engine()
    samples = []
    with av.open(path) as media:
        stream = media.streams.video[0]
        media.seek(int((origin + Fraction(start, 1000)) / stream.time_base), stream=stream)
        target = start
        for frame in media.decode(stream):
            ms = round((frame.pts * frame.time_base - origin) * 1000)
            if ms >= end:
                break
            if ms < target:
                continue
            width = min(576, frame.width)
            height = max(2, round(frame.height * width / frame.width))
            image = frame.reformat(width=width, height=height, format="bgr24").to_ndarray()
            _, lines, _ = engine(image[height // 2:], cls=False)
            samples.append([ms, [(text, float(score)) for text, score in lines]])
            while target <= ms:
                target += 250
    print(json.dumps(samples, ensure_ascii=True))


if __name__ == "__main__":
    if sys.argv[1] == "--frames":
        print(json.dumps(_batch(json.loads(sys.argv[3]), float(sys.argv[2])), ensure_ascii=True))
    else:
        _worker(sys.argv[1], Fraction(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
