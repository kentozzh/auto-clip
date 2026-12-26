"""PySceneDetect + CPU Silero ONNX; frame indices are never used as a clock.

Inference runs in a child process so native decoders and model startup are also
bounded by the caller's deadline. No downloads and no torch dependency.
"""

import itertools
import json
import os
import shutil
import sys
import uuid
import wave
from datetime import datetime
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from auto_clip.media.timeline import (
    MediaError,
    ceil_ms,
    floor_ms,
    fraction,
    rational,
    remaining,
    run_tool,
    sha256,
)
from auto_clip.models import (
    BoundaryEvidence,
    Keyframe,
    MediaRef,
    PreparedMedia,
    PtsInterval,
    Shot,
    SpeechRegion,
)

DEFAULT_MODEL = Path(".cache/models/silero_vad.onnx")


def detect_boundaries(
    media: PreparedMedia, deadline_at: datetime, *, model_path: Path | None = None
) -> BoundaryEvidence:
    remaining(deadline_at)
    model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL
    if media.audio is not None and not model_path.is_file():
        raise MediaError("configuration_invalid", f"Silero ONNX model missing: {model_path}")
    work_dir = media.proxy.path.parent
    keyframe_dir = work_dir / f"keyframes-{uuid.uuid4().hex}"
    with TemporaryDirectory(prefix=".boundaries-", dir=work_dir) as temporary:
        staging_dir = Path(temporary) / "keyframes"
        request = Path(temporary) / "request.json"
        request.write_text(
            json.dumps(
                {
                    "media": media.model_dump(mode="json"),
                    "deadline": deadline_at.isoformat(),
                    "model_path": str(model_path.resolve()),
                    "staging_dir": str(staging_dir),
                    "keyframe_dir": str(keyframe_dir),
                }
            ),
            encoding="utf-8",
        )
        output = run_tool(
            [sys.executable, "-m", "auto_clip.media.boundaries", str(request)],
            deadline_at,
            env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
        )
        payload = json.loads(output)
        result = BoundaryEvidence.model_validate(payload["evidence"])
        for keyframe in result.keyframes:
            if (
                keyframe.media.path.parent != keyframe_dir
                or sha256(staging_dir / keyframe.media.path.name, deadline_at)
                != keyframe.media.sha256
            ):
                raise MediaError("media_failed", "Staged keyframe identity changed")
        manifest_path = Path(temporary) / "boundaries-manifest.json"
        manifest_path.write_text(json.dumps(payload["manifest"], indent=2), encoding="utf-8")
        remaining(deadline_at)
        staging_dir.replace(keyframe_dir)
        try:
            remaining(deadline_at)
            manifest_path.replace(work_dir / manifest_path.name)
        except BaseException:
            # This exact generation was just created above. Existing generations
            # stay intact so a failed rerun cannot break an earlier manifest.
            if keyframe_dir.resolve().parent == work_dir.resolve():
                shutil.rmtree(keyframe_dir)
            raise
    return result


def _shots(media: PreparedMedia, deadline_at: datetime) -> tuple[Shot, ...]:
    import av
    from scenedetect.detectors import AdaptiveDetector

    video = next(stream for stream in media.source.streams if stream.kind == "video")
    timeline = next(
        stream for stream in media.timeline.streams if stream.stream_index == video.stream_index
    )
    source_base = fraction(timeline.original_time_base)
    origin = fraction(media.timeline.common_origin)
    source_points = timeline.points
    detector = AdaptiveDetector(min_scene_len=1)
    cuts, decoded_times = [], []
    end = None
    with av.open(str(media.proxy.path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            remaining(deadline_at)
            if frame.pts is None or index >= len(source_points):
                raise MediaError("media_failed", "Proxy frame has no matching source PTS")
            timestamp = Fraction(frame.pts) * frame.time_base
            expected = fraction(source_points[index].original_pts) * source_base - origin
            if timestamp != expected:
                raise MediaError("media_failed", "Proxy/source frame timestamps disagree")
            decoded_times.append(expected)
            end = timestamp + Fraction(frame.duration) * frame.time_base
            cuts.extend(detector.process_frame(index, frame.to_ndarray(format="bgr24")))
    if not decoded_times or len(decoded_times) != len(source_points) or end <= decoded_times[-1]:
        raise MediaError("media_failed", "Incomplete proxy frame clock")
    cuts = sorted({0, *cuts, len(decoded_times)})
    shots = []
    for start_index, end_index in itertools.pairwise(cuts):
        start = decoded_times[start_index]
        stop = decoded_times[end_index] if end_index < len(decoded_times) else end
        shots.append(
            Shot(
                shot_id=f"shot-{len(shots) + 1}",
                start_ms=floor_ms(start),
                end_ms=ceil_ms(stop),
                pts=PtsInterval(
                    start_pts=rational((start + origin) / source_base),
                    end_pts=rational((stop + origin) / source_base),
                ),
            )
        )
    return tuple(shots)


def _representatives(
    media: PreparedMedia,
    shots: tuple[Shot, ...],
    staging_dir: Path,
    keyframe_dir: Path,
    deadline_at: datetime,
) -> tuple[tuple[Shot, ...], tuple[Keyframe, ...]]:
    import av
    import cv2

    video = next(stream for stream in media.source.streams if stream.kind == "video")
    timeline = next(
        stream for stream in media.timeline.streams if stream.stream_index == video.stream_index
    )
    base, origin = fraction(timeline.original_time_base), fraction(media.timeline.common_origin)
    points = [fraction(point.original_pts) for point in timeline.points]
    chosen = {}
    for shot in shots:
        remaining(deadline_at)
        start, end = fraction(shot.pts.start_pts), fraction(shot.pts.end_pts)
        midpoint = (start + end) / 2
        candidates = [index for index, point in enumerate(points) if start <= point < end]
        if not candidates:
            raise MediaError("media_failed", "Shot has no decoded frame for representative image")
        # Compare native rational timestamps, never nominal FPS or ordinal midpoint.
        selected = min(candidates, key=lambda index: (abs(points[index] - midpoint), points[index]))
        chosen[selected] = shot
    staging_dir.mkdir()
    keyframes, linked_shots = [], []
    with av.open(str(media.proxy.path)) as container:
        sample_aspect = container.streams.video[0].sample_aspect_ratio or Fraction(1)
        for index, frame in enumerate(container.decode(video=0)):
            remaining(deadline_at)
            if index not in chosen:
                continue
            timestamp = Fraction(frame.pts) * frame.time_base if frame.pts is not None else None
            expected = points[index] * base - origin
            if timestamp != expected:
                raise MediaError("media_failed", "Representative frame/source timestamps disagree")
            shot = chosen[index]
            frame_id = f"frame-{shot.shot_id}"
            filename = frame_id + ".jpg"
            image = frame.to_ndarray(format="bgr24")
            # JPEG has no video SAR metadata. Convert display geometry to square
            # pixels before encoding so faces and text retain their proportions.
            width = max(1, round(frame.width * sample_aspect))
            height = frame.height
            scale = min(Fraction(1), Fraction(720, max(width, height)))
            width, height = max(1, round(width * scale)), max(1, round(height * scale))
            if (width, height) != (frame.width, frame.height):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            encoded, image = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not encoded:
                raise MediaError("media_failed", "Representative JPEG encoding failed")
            staging_path = staging_dir / filename
            staging_path.write_bytes(image.tobytes())
            keyframes.append(
                Keyframe(
                    frame_id=frame_id,
                    time_ms=floor_ms(expected),
                    pts=rational(points[index]),
                    media=MediaRef(
                        path=keyframe_dir / filename,
                        sha256=sha256(staging_path, deadline_at),
                        mime_type="image/jpeg",
                        kind="image",
                    ),
                )
            )
            linked_shots.append(shot.model_copy(update={"representative_frame_id": frame_id}))
    if len(keyframes) != len(shots):
        raise MediaError("media_failed", "Incomplete representative frame extraction")
    return tuple(linked_shots), tuple(keyframes)


def _speech(media: PreparedMedia, model_path: Path, deadline_at: datetime):
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    remaining(deadline_at)
    with wave.open(str(media.audio.path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise MediaError("media_failed", "VAD requires 16 kHz mono PCM16 prepared audio")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    samples = samples.astype(np.float32) / 32768
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, 64), dtype=np.float32)
    probabilities = []
    for start in range(0, len(samples), 512):
        remaining(deadline_at)
        chunk = np.zeros((1, 512), dtype=np.float32)
        chunk[0, : min(512, len(samples) - start)] = samples[start : start + 512]
        model_input = np.concatenate((context, chunk), axis=1)
        output, state = session.run(
            None, {"input": model_input, "state": state, "sr": np.array(16000, dtype=np.int64)}
        )
        context = chunk[:, -64:]
        probability = float(output.reshape(-1)[0])
        if not 0 <= probability <= 1:
            raise MediaError("media_failed", "VAD produced an invalid probability")
        probabilities.append(probability)
    # Conservative protection: retain any positive window, pad both ends 64ms,
    # and merge gaps <=160ms. VAD never removes audio/video or invents dialogue.
    intervals = []
    for index, probability in enumerate(probabilities):
        if probability < 0.5:
            continue
        start, end = max(0, index * 512 - 1024), min(len(samples), (index + 1) * 512 + 1024)
        if intervals and start <= intervals[-1][1] + 2560:
            intervals[-1][1] = max(end, intervals[-1][1])
        else:
            intervals.append([start, end])
    offset = media.audio.offset_ms
    regions = tuple(
        SpeechRegion(
            region_id=f"speech-{index + 1}",
            start_ms=max(0, floor_ms(Fraction(start, 16000)) + offset),
            end_ms=ceil_ms(Fraction(end, 16000)) + offset,
        )
        for index, (start, end) in enumerate(intervals)
    )
    return regions, {
        "provider": "CPUExecutionProvider",
        "model_sha256": sha256(model_path, deadline_at),
        "model_file": model_path.name,
        "threshold": 0.5,
        "window_samples": 512,
        "padding_samples": 1024,
        "merge_gap_samples": 2560,
    }


def _worker(request: dict) -> dict:
    media = PreparedMedia.model_validate(request["media"])
    deadline_at = datetime.fromisoformat(request["deadline"])
    remaining(deadline_at)
    if sha256(media.proxy.path, deadline_at) != media.proxy.sha256:
        raise MediaError("media_failed", "Prepared proxy hash changed")
    shots = _shots(media, deadline_at)
    shots, keyframes = _representatives(
        media, shots, Path(request["staging_dir"]), Path(request["keyframe_dir"]), deadline_at
    )
    regions, vad = (), None
    if media.audio is not None:
        if sha256(media.audio.path, deadline_at) != media.audio.sha256:
            raise MediaError("media_failed", "Prepared audio hash changed")
        regions, vad = _speech(media, Path(request["model_path"]), deadline_at)
    evidence = BoundaryEvidence(shots=shots, speech_regions=regions, keyframes=keyframes)
    return {
        "evidence": evidence.model_dump(mode="json"),
        "manifest": {
            "schema_version": "1",
            "source_sha256": media.source.sha256,
            "proxy_sha256": media.proxy.sha256,
            "versions": {
                name: version(name) for name in ("av", "scenedetect", "numpy", "onnxruntime")
            },
            "detector": "AdaptiveDetector",
            "keyframe_source": "proxy frames mapped to original native PTS",
            "keyframe_selection": "nearest actual presentation timestamp to each shot midpoint",
            "keyframe_geometry": "square pixels preserving display aspect ratio; max edge 720",
            "vad": vad,
            "evidence": evidence.model_dump(mode="json"),
        },
    }


if __name__ == "__main__":
    try:
        print(json.dumps(_worker(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))))
    except Exception as exc:  # noqa: BLE001 - child process boundary reports native-library failures
        print(f"Boundary detection failed: {exc}", file=sys.stderr)
        sys.exit(1)
