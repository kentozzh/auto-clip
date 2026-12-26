"""Sample decoded source and output content at every rendered segment."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

from auto_clip.media.render import _canvas, _fit, _seconds
from auto_clip.media.timeline import MediaError, fraction, remaining, run_tool
from auto_clip.models import BundleClipPolicy, BundleValidatedPlan, PreparedMedia


def _frames_at(path: Path, times: list[Fraction], deadline_at: datetime) -> list[np.ndarray]:
    ordered = sorted(enumerate(times), key=lambda item: item[1])
    result: list[np.ndarray | None] = [None] * len(times)
    index = 0
    previous = None
    previous_time = None
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            remaining(deadline_at)
            if frame.pts is None:
                raise MediaError("media_failed", "Decoded frame lacks PTS during source check")
            now = Fraction(frame.pts) * Fraction(frame.time_base)
            while index < len(ordered) and ordered[index][1] <= now:
                target = ordered[index][1]
                chosen = (
                    previous
                    if previous is not None and now - target > target - previous_time
                    else frame
                )
                result[ordered[index][0]] = chosen.to_ndarray(format="rgb24")
                index += 1
            previous, previous_time = frame, now
        if previous is None:
            raise MediaError("media_failed", "Source check found no decoded video")
        while index < len(ordered):
            result[ordered[index][0]] = previous.to_ndarray(format="rgb24")
            index += 1
    return result


def _expected_image(image: np.ndarray, media: PreparedMedia, canvas: tuple[int, int]) -> np.ndarray:
    video = next(stream for stream in media.source.streams if stream.kind == "video")
    rotation = video.rotation_degrees % 360
    if rotation == 90:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif rotation == 180:
        image = cv2.rotate(image, cv2.ROTATE_180)
    elif rotation == 270:
        image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    width, height = _fit(media, canvas)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)
    top, left = (canvas[1] - height) // 2, (canvas[0] - width) // 2
    return cv2.copyMakeBorder(
        image,
        top,
        canvas[1] - height - top,
        left,
        canvas[0] - width - left,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )


def compare_video_content(
    output: Path,
    plan: BundleValidatedPlan,
    media_by_episode: dict[str, PreparedMedia],
    policy: BundleClipPolicy,
    deadline_at: datetime,
) -> tuple[bool, float]:
    """Check three interior frames per segment after the planned aspect transform."""
    canvas = _canvas(media_by_episode[plan.segments[0].episode_id], policy)
    source_times: dict[str, list[Fraction]] = defaultdict(list)
    output_times: list[Fraction] = []
    locations: list[tuple[str, int]] = []
    for segment in plan.render_map.segments:
        source_start = fraction(segment.source_start_pts) * fraction(segment.source_time_base)
        duration = Fraction(segment.output_end_ms - segment.output_start_ms, 1000)
        for portion in (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5)):
            offset = duration * portion
            locations.append((segment.episode_id, len(source_times[segment.episode_id])))
            source_times[segment.episode_id].append(source_start + offset)
            output_times.append(Fraction(segment.output_start_ms, 1000) + offset)
    expected = {
        episode_id: _frames_at(media_by_episode[episode_id].source.path, times, deadline_at)
        for episode_id, times in source_times.items()
    }
    actual = _frames_at(output, output_times, deadline_at)
    errors = []
    for index, (episode_id, local_index) in enumerate(locations):
        source = media_by_episode[episode_id]
        reference = _expected_image(expected[episode_id][local_index], source, canvas)
        reference = cv2.resize(reference, (32, 18), interpolation=cv2.INTER_AREA)
        observed = cv2.resize(actual[index], (32, 18), interpolation=cv2.INTER_AREA)
        errors.append(
            float(np.mean(np.abs(reference.astype(np.int16) - observed.astype(np.int16))))
        )
    largest = max(errors, default=255.0)
    return largest <= 35.0, largest


def _pcm(
    path: Path,
    output: Path,
    deadline_at: datetime,
    *,
    origin: Fraction | None,
    duration_ms: int | None = None,
) -> np.ndarray:
    args = ["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-y"]
    if origin is not None:
        args.append("-copyts")
    args.extend(["-i", str(path), "-map", "0:a:0", "-vn"])
    if origin is not None:
        filter_expr = (
            f"asetpts=PTS-{_seconds(origin)}/TB,"
            "aresample=16000:async=1:min_hard_comp=0:first_pts=0,"
            f"apad,atrim=duration={_seconds(Fraction(duration_ms, 1000))}"
        )
        args.extend(
            [
                "-af",
                filter_expr,
            ]
        )
    args.extend(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "s16le", str(output)])
    run_tool(args, deadline_at)
    return np.fromfile(output, dtype="<i2")


def _fixed_length(samples: np.ndarray, length: int) -> np.ndarray:
    return np.pad(samples[:length], (0, max(0, length - len(samples))))


def _envelope(samples: np.ndarray) -> np.ndarray:
    length = len(samples) // 160 * 160
    if not length:
        return np.zeros(0, dtype=np.float64)
    blocks = samples[:length].astype(np.float64).reshape(-1, 160)
    return np.sqrt(np.mean(blocks * blocks, axis=1))


def compare_audio_content(
    output: Path,
    plan: BundleValidatedPlan,
    media_by_episode: dict[str, PreparedMedia],
    deadline_at: datetime,
) -> tuple[bool, float, bool]:
    """Compare 10 ms energy envelopes on the mapped clock and obvious seam jumps."""
    total = plan.render_map.segments[-1].output_end_ms * 16
    with TemporaryDirectory(prefix=".audio-check-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        rendered = _fixed_length(
            _pcm(output, temporary / "rendered.raw", deadline_at, origin=None), total
        )
        sources: dict[str, np.ndarray] = {}
        for episode_id, media in media_by_episode.items():
            end_ms = max(
                (
                    segment.source_end_ms
                    for segment in plan.render_map.segments
                    if segment.episode_id == episode_id
                ),
                default=0,
            )
            if not end_ms:
                continue
            if media.audio is None:
                sources[episode_id] = np.zeros(end_ms * 16, dtype=np.int16)
            else:
                origin = fraction(media.timeline.common_origin)
                sources[episode_id] = _fixed_length(
                    _pcm(
                        media.source.path,
                        temporary / f"source-{len(sources)}.raw",
                        deadline_at,
                        origin=origin,
                        duration_ms=end_ms,
                    ),
                    end_ms * 16,
                )
    largest_error = 0.0
    for segment in plan.render_map.segments:
        source = sources[segment.episode_id][
            segment.source_start_ms * 16 : segment.source_end_ms * 16
        ]
        output_slice = rendered[segment.output_start_ms * 16 : segment.output_end_ms * 16]
        reference, observed = _envelope(source), _envelope(output_slice)
        if not len(reference):
            continue
        source_energy = float(np.sum(reference))
        output_energy = float(np.sum(observed))
        if source_energy < 500:
            error = output_energy / max(len(observed) * 100.0, 1.0)
        else:
            gain = output_energy / source_energy
            if not 0.4 <= gain <= 2.5:
                error = 1.0
            else:
                scaled = reference * gain
                error = float(np.sum(np.abs(scaled - observed))) / max(float(np.sum(scaled)), 1.0)
        largest_error = max(largest_error, error)
    seam_ok = True
    for segment in plan.render_map.segments[:-1]:
        seam = segment.output_end_ms * 16
        before = rendered[max(0, seam - 8_000) : seam].astype(np.float64)
        after = rendered[seam : min(len(rendered), seam + 8_000)].astype(np.float64)
        if not len(before) or not len(after):
            continue
        left = float(np.sqrt(np.mean(before * before)))
        right = float(np.sqrt(np.mean(after * after)))
        if min(left, right) > 250 and max(left, right) / min(left, right) > 10:
            seam_ok = False
    return largest_error <= 0.2, largest_error, seam_ok
