"""Prepare synchronized full-length analysis media without deleting silence."""

import json
import logging
import math
import os
from collections.abc import Callable
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from auto_clip.config import DEFAULT_MAX_SOURCE_DURATION_S
from auto_clip.media.timeline import (
    MediaError,
    ceil_ms,
    decoded_clock,
    floor_ms,
    fraction,
    make_timeline,
    probe,
    rational,
    remaining,
    run_tool,
    sha256,
)
from auto_clip.models import (
    BundleClipPolicy,
    ClipPolicy,
    MediaRef,
    MediaStream,
    MsInterval,
    PreparedAudio,
    PreparedMedia,
    SourceAsset,
)

_MIN_SOURCE_DURATION_SECONDS = 30
_LOG = logging.getLogger(__name__)


class SourceDurationError(MediaError):
    def __init__(self, duration_ms: int, min_duration_ms: int, max_duration_ms: int):
        self.duration_ms = duration_ms
        self.min_duration_ms = min_duration_ms
        self.max_duration_ms = max_duration_ms
        super().__init__(
            "input_invalid",
            f"Decoded presentation duration is {duration_ms} ms; "
            f"expected {min_duration_ms}–{max_duration_ms} ms",
        )


def _proxy_timecode_filter(ffmpeg: str, deadline_at: datetime) -> str:
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    fonts = (
        windows_fonts / "consola.ttf",
        windows_fonts / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
    )
    font = next((path for path in fonts if path.is_file()), None)
    if font is None:
        return ""
    filters = run_tool([ffmpeg, "-hide_banner", "-v", "error", "-filters"], deadline_at)
    if not any(line.split()[1:2] == ["drawtext"] for line in filters.splitlines()):
        return ""
    font_path = font.resolve().as_posix().replace(":", r"\:")
    return (
        f",drawtext=fontfile='{font_path}':text='%{{pts\\:hms}}':"
        "fontsize='max(8,min(w,h)*0.078)':fontcolor=white:"
        "box=1:boxcolor=black@0.85:boxborderw=3:x=6:y=6"
    )


def _main_video(streams: list[dict]) -> dict | None:
    return next(
        (s for s in streams if s["codec_type"] == "video"
         and not s.get("disposition", {}).get("attached_pic")),
        None,
    )


def _probe_source_packets(path: Path, deadline: datetime, ffprobe: str) -> dict:
    """Read a tentative video clock and independently decode the selected audio."""
    command = [ffprobe, "-v", "error", "-err_detect", "explode"]
    output = ["-of", "json", str(path)]
    try:
        info = json.loads(run_tool(command + [
            "-select_streams", "v", "-show_packets", "-show_streams", "-show_format",
            "-show_entries", "packet=stream_index,pts,duration,flags:stream:format",
        ] + output, deadline))
        video = _main_video(info["streams"])
        if video is None or len(info["streams"]) != 1:
            raise ValueError("Single-decode preparation needs one video stream")
        frames = [packet for packet in info.pop("packets")
                  if packet["stream_index"] == video["index"]]
        if any(int(packet["duration"]) <= 0 or {"C", "D"}.intersection(packet["flags"])
               for packet in frames):
            raise ValueError("Invalid or discarded video packet")
        frames.sort(key=lambda packet: int(packet["pts"]))
        audio = json.loads(run_tool(command + [
            "-select_streams", "a", "-show_frames", "-show_streams",
            "-show_entries", "frame=stream_index,pts,duration,nb_samples:stream",
        ] + output, deadline))
        info["streams"].extend(audio["streams"])
        info["frames"] = frames + audio.get("frames", [])
        return info
    except (KeyError, TypeError, ValueError) as error:
        raise MediaError("media_failed", "Source packet timing is unavailable") from error


def _check_decoded_video(
    output: str, video: dict, points: list[int], ends: list[Fraction]
) -> None:
    try:
        time_base = Fraction(video["time_base"])
        frame_clock = []
        audit_time_base = None
        for line in output.splitlines():
            if line.startswith("#tb 0:"):
                audit_time_base = Fraction(line.split(":", 1)[1].strip())
            elif line and not line.startswith("#"):
                stream, _, pts, duration, *_ = line.split(",")
                if int(stream) != 0:
                    raise ValueError("Unexpected audit stream")
                frame_clock.append((int(pts), (int(pts) + int(duration)) * time_base))
        if audit_time_base != time_base or frame_clock != list(zip(points, ends)):
            raise ValueError("Decoded source timing differs from the packet clock")
    except (ValueError, ZeroDivisionError) as error:
        raise MediaError("media_failed", "Could not verify the original video frame clock") from error


def _stream_model(stream: dict) -> MediaStream:
    aspect = stream.get("sample_aspect_ratio", "0:1").replace(":", "/")
    rotation = next(
        (int(item["rotation"]) for item in stream.get("side_data_list", []) if "rotation" in item),
        0,
    )
    return MediaStream(
        stream_index=stream["index"],
        kind=stream["codec_type"],
        codec=stream["codec_name"],
        time_base=rational(Fraction(stream["time_base"])),
        start_pts=rational(int(stream["start_pts"])) if "start_pts" in stream else None,
        duration_pts=rational(int(stream["duration_ts"])) if "duration_ts" in stream else None,
        width=stream.get("width"),
        height=stream.get("height"),
        sample_rate=int(stream["sample_rate"]) if "sample_rate" in stream else None,
        channels=stream.get("channels"),
        rotation_degrees=rotation,
        sample_aspect_ratio=rational(Fraction(aspect)) if Fraction(aspect) > 0 else None,
    )


def _audio_filter(origin: Fraction, duration: Fraction) -> str:
    samples = math.ceil(duration * 16_000)
    return (
        f"asetpts=PTS-({origin.numerator}/{origin.denominator})/TB,"
        "aresample=16000:async=1:min_hard_comp=0:first_pts=0,"
        f"apad,atrim=end_sample={samples}"
    )


def _bounded_proxy_rates(max_bytes: int, duration: Fraction, has_audio: bool) -> tuple[int, int]:
    # Reserve 15% for audio encoder variation and mux overhead. The one-second
    # VBV buffer also counts against the video payload budget.
    payload_bits = max_bytes * 8 * Fraction(85, 100)
    audio_rates = (48_000, 32_000) if has_audio else (0,)
    for audio_bitrate in audio_rates:
        video_bitrate = math.floor((payload_bits - audio_bitrate * duration) / (duration + 1))
        if video_bitrate >= 32_000:
            return video_bitrate, audio_bitrate
    raise MediaError("media_failed", "Video proxy budget is too small for the complete episode")


def _check_proxy_audio(info: dict, expected: bool, duration: Fraction) -> None:
    audio = next((stream for stream in info["streams"] if stream["codec_type"] == "audio"), None)
    if (audio is not None) != expected:
        raise MediaError("media_failed", "Proxy did not preserve the presence of the source audio")
    if audio is None:
        return
    frames = [frame for frame in info.get("frames", []) if frame["stream_index"] == audio["index"]]
    pts, ends = decoded_clock(audio, frames)
    # AAC at 16 kHz can differ by one codec frame plus the WAV's sample rounding.
    tolerance = Fraction(1025, 16_000)
    start = pts[0] * Fraction(audio["time_base"])
    if abs(start) > tolerance or abs(ends[-1] - duration) > tolerance:
        raise MediaError("media_failed", "Proxy audio did not cover the complete episode")


def prepare_media(
    source_path: Path,
    work_dir: Path,
    policy: ClipPolicy | BundleClipPolicy,
    deadline_at: datetime,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    output_first: bool = False,
    max_source_duration_s: int = DEFAULT_MAX_SOURCE_DURATION_S,
    expected_source_hash: str | None = None,
    expected_source_size: int | None = None,
    on_audio_ready: Callable[[PreparedAudio | None], None] | None = None,
    proxy_max_bytes: int | None = None,
    proxy_max_long_edge: int = 720,
    proxy_timecode: bool = False,
    single_decode: bool = True,
) -> PreparedMedia:
    """Prepare media and optionally publish an early WAV before proxy validation.

    On a single-decode fallback the final WAV may differ from the early WAV.
    Both paths remain readable so an ASR consumer can compare their identities.
    """
    remaining(deadline_at)
    source_path, work_dir = Path(source_path).resolve(), Path(work_dir).resolve()
    if expected_source_hash is not None and not source_path.is_file():
        raise MediaError("source_identity_changed", "Submitted source file is missing")
    if not source_path.is_file() or source_path.suffix.lower() not in {".mp4", ".mov"}:
        raise MediaError("input_invalid", "Input must be an existing MP4 or MOV file")
    size = source_path.stat().st_size
    if expected_source_size is not None and size != expected_source_size:
        raise MediaError("source_identity_changed", "Submitted source file size changed")
    if expected_source_hash is not None and not 0 < size <= 500_000_000:
        raise MediaError("source_identity_changed", "Bundle source content changed after submission")
    if not 0 < size <= 500_000_000:
        raise MediaError("input_invalid", "Input must contain 1–500,000,000 bytes")
    if source_path in {work_dir / "proxy.mp4", work_dir / "audio.wav"}:
        raise MediaError("input_invalid", "Source must not be an analysis output path")
    source_hash = sha256(source_path, deadline_at)
    if expected_source_hash is not None and source_hash != expected_source_hash:
        raise MediaError("source_identity_changed", "Bundle source content changed after submission")
    published = False

    def publish_once(audio: PreparedAudio | None) -> None:
        nonlocal published
        if not published and on_audio_ready is not None:
            published = True
            on_audio_ready(audio)

    options = {
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "output_first": output_first,
        "max_source_duration_s": max_source_duration_s,
        "proxy_max_bytes": proxy_max_bytes,
        "proxy_max_long_edge": proxy_max_long_edge,
        "proxy_timecode": proxy_timecode,
        "on_audio_ready": publish_once if on_audio_ready is not None else None,
    }
    if single_decode and output_first and proxy_max_bytes is not None:
        try:
            info = _probe_source_packets(source_path, deadline_at, ffprobe)
            return _prepare_outputs(
                source_path, work_dir, policy, deadline_at, source_hash, size, info,
                clock_method="single_decode", audit_source=True, **options,
            )
        except MediaError as error:
            if error.code not in {"input_invalid", "media_failed"}:
                raise
            _LOG.info("Falling back to a separate source decode: %s", error)
        clock_method = "decoded_probe_fallback"
    else:
        clock_method = "decoded_probe"
    return _prepare_outputs(
        source_path, work_dir, policy, deadline_at, source_hash, size,
        probe(source_path, deadline_at, ffprobe), clock_method=clock_method, **options,
    )


def _prepare_outputs(
    source_path: Path,
    work_dir: Path,
    policy: ClipPolicy | BundleClipPolicy,
    deadline_at: datetime,
    source_hash: str,
    size: int,
    info: dict,
    *,
    ffmpeg: str,
    ffprobe: str,
    output_first: bool,
    max_source_duration_s: int,
    proxy_max_bytes: int | None,
    proxy_max_long_edge: int,
    proxy_timecode: bool,
    on_audio_ready: Callable[[PreparedAudio | None], None] | None,
    clock_method: str,
    audit_source: bool = False,
) -> PreparedMedia:
    if not {"mov", "mp4"}.intersection(info.get("format", {}).get("format_name", "").split(",")):
        raise MediaError("input_invalid", "Container is not MP4/MOV")
    video = _main_video(info["streams"])
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if video is None:
        raise MediaError("input_invalid", "Input needs a decodable video stream")
    selected = [video] + ([audio] if audio else [])
    clocks = []
    for stream in selected:
        # FFprobe includes subtitle records without stream_index in the frames array.
        # Keep strict stream checks for every decoded audio/video frame.
        frames = [
            f for f in info.get("frames", [])
            if f.get("media_type") != "subtitle" and f["stream_index"] == stream["index"]
        ]
        pts, ends = decoded_clock(stream, frames)
        clocks.append((stream, pts, ends))
    timeline = make_timeline(clocks)
    origin = fraction(timeline.common_origin)
    # Shift on a clock that represents both the video PTS and the shared
    # origin exactly. Subtracting on the source clock can round a valid audio
    # origin (e.g. 7ms between 1/10240s video ticks) before encoding even starts.
    proxy_timescale = math.lcm(Fraction(video["time_base"]).denominator, origin.denominator)
    origin_ticks = int(origin * proxy_timescale)
    duration = max(max(ends) for _, _, ends in clocks) - origin
    minimum = 0 if output_first else _MIN_SOURCE_DURATION_SECONDS
    if duration <= 0 or not minimum <= duration <= max_source_duration_s:
        raise SourceDurationError(ceil_ms(duration), minimum * 1000, max_source_duration_s * 1000)
    work_dir.mkdir(parents=True, exist_ok=True)
    versions = {
        name: run_tool([tool, "-version"], deadline_at).splitlines()[0]
        for name, tool in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe))
    }
    source = SourceAsset(
        asset_id=source_hash,
        sha256=source_hash,
        path=source_path,
        original_name=source_path.name,
        size_bytes=size,
        streams=tuple(_stream_model(s) for s in selected),
        duration_ms=ceil_ms(duration),
    )
    warnings = []
    video_start = clocks[0][1][0] * Fraction(video["time_base"]) - origin
    video_end = max(clocks[0][2])
    with TemporaryDirectory(prefix=".prepare-", dir=work_dir) as temporary:
        temporary = Path(temporary)
        # Keep the speculative WAV immutable until the ASR consumer finishes.
        audio_name = "audio-single-decode.wav" if audit_source and on_audio_ready else "audio.wav"
        audio_path, proxy_path = temporary / audio_name, temporary / "proxy.mp4"
        prepared_audio = None
        if audio:
            try:
                run_tool(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-v",
                        "error",
                        "-nostdin",
                        "-y",
                        "-copyts",
                        "-i",
                        str(source_path),
                        "-map",
                        f"0:{audio['index']}",
                        "-vn",
                        "-af",
                        _audio_filter(origin, duration),
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        str(audio_path),
                    ],
                    deadline_at,
                )
                prepared_audio = PreparedAudio(
                    path=work_dir / audio_name,
                    sha256=sha256(audio_path, deadline_at),
                    sample_rate=16000,
                    channels=1,
                    offset_ms=0,
                )
            except MediaError as error:
                if not output_first or error.code != "media_failed":
                    raise
                audio_path.unlink(missing_ok=True)
                warnings.append(f"ASR audio preparation: {error}")
        if on_audio_ready is not None:
            if prepared_audio is not None:
                # Keep the WAV at one path while the ASR worker and FFmpeg read it.
                audio_path = audio_path.replace(prepared_audio.path)
            on_audio_ready(prepared_audio)
        timecode = ""
        try:
            if proxy_timescale > 2_147_483_647:
                raise MediaError("media_failed", "Common timestamp precision exceeds MP4 time-base limits")
            edge = min(proxy_max_long_edge, policy.max_long_edge)
            timecode = _proxy_timecode_filter(ffmpeg, deadline_at) if proxy_timecode else ""
            if proxy_timecode and not timecode:
                warnings.append("Video proxy timecode unavailable with installed FFmpeg or fonts")
            audio_bitrate = 64_000
            video_args = ["-preset", "ultrafast", "-crf", "28"]
            if proxy_max_bytes is not None:
                video_rate, audio_bitrate = _bounded_proxy_rates(
                    proxy_max_bytes, duration, audio is not None
                )
                rate = str(video_rate)
                video_args = [
                    "-preset", "veryfast", "-b:v", rate, "-maxrate:v", rate, "-bufsize:v", rate
                ]
            args = [
                ffmpeg,
                "-hide_banner",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-copyts",
            ]
            if audit_source:
                args += ["-xerror", "-err_detect", "explode"]
            args += ["-i", str(source_path)]
            if prepared_audio is not None:
                args += ["-i", str(audio_path)]
            args += [
                "-map",
                f"0:{video['index']}",
                "-vf",
                (
                    f"settb=expr=1/{proxy_timescale},setpts=PTS-{origin_ticks},"
                    f"scale=w='min(iw,{edge})':h='min(ih,{edge})':"
                    f"force_original_aspect_ratio=decrease:force_divisible_by=2{timecode}"
                ),
                "-c:v",
                "libx264",
                *video_args,
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-fps_mode",
                "passthrough",
                "-enc_time_base:v",
                f"1:{proxy_timescale}",
                "-video_track_timescale",
                str(proxy_timescale),
            ]
            audio_args = []
            if prepared_audio is not None:
                audio_args = ["-map", "1:a:0"]
            elif audio is not None and proxy_max_bytes is not None:
                audio_args = [
                    "-map", f"0:{audio['index']}", "-af", _audio_filter(origin, duration),
                    "-ar", "16000", "-ac", "1",
                ]
            if audio_args:
                # The fast coder avoids pathological two-loop searches on tonal
                # 16 kHz signals in FFmpeg builds, without changing the audio clock.
                args += audio_args + [
                    "-c:a", "aac", "-aac_coder", "fast", "-b:a", str(audio_bitrate),
                ]
            args += ["-avoid_negative_ts", "disabled", "-movflags", "+faststart", str(proxy_path)]
            if audit_source:
                # Map the same input stream to the encoder and a timestamp-only output.
                args += [
                    "-map", f"0:{video['index']}", "-c:v", "wrapped_avframe",
                    "-enc_time_base:v", video["time_base"], "-fps_mode", "passthrough",
                    "-avoid_negative_ts", "disabled", "-f", "framecrc", "pipe:1",
                ]
            decoded = run_tool(args, deadline_at)
            if audit_source:
                _check_decoded_video(decoded, video, clocks[0][1], clocks[0][2])
            if proxy_max_bytes is not None and proxy_path.stat().st_size > proxy_max_bytes:
                raise MediaError("media_failed", "Complete video proxy exceeds the inline media limit")
            proxy_info = probe(proxy_path, deadline_at, ffprobe)
            pv = next(s for s in proxy_info["streams"] if s["codec_type"] == "video")
            proxy_frames = [f for f in proxy_info["frames"] if f["stream_index"] == pv["index"]]
            proxy_pts, proxy_ends = decoded_clock(pv, proxy_frames)
            source_pts = clocks[0][1]
            source_base, proxy_base = Fraction(video["time_base"]), Fraction(pv["time_base"])
            if len(source_pts) != len(proxy_pts) or any(
                a * source_base - origin != b * proxy_base for a, b in zip(clocks[0][1], proxy_pts)
            ):
                raise MediaError(
                    "media_failed", "Proxy did not preserve source presentation timestamps"
                )
            if max(proxy_ends) != max(clocks[0][2]) - origin:
                raise MediaError("media_failed", "Proxy did not preserve final frame presentation end")
            if proxy_max_bytes is not None:
                _check_proxy_audio(proxy_info, audio is not None, duration)
            proxy = MediaRef(
                path=work_dir / "proxy.mp4",
                sha256=sha256(proxy_path, deadline_at),
                mime_type="video/mp4",
                kind="video",
            )
        except MediaError as error:
            if audit_source or not output_first or error.code != "media_failed":
                raise
            proxy_path.unlink(missing_ok=True)
            proxy, proxy_base, proxy_pts, proxy_ends = None, None, (), ()
            warnings.append(f"Video proxy preparation: {error}")
        result = PreparedMedia(
            source=source,
            timeline=timeline,
            audio=prepared_audio,
            proxy=proxy,
            video_presentation=MsInterval(
                start_ms=floor_ms(video_start),
                end_ms=ceil_ms(video_end - origin),
            ),
            video_end=rational(video_end),
            analysis_warnings=tuple(warnings),
        )
        manifest = {
            "schema_version": "1",
            "source_sha256": source_hash,
            "versions": versions,
            "prepared_media": result.model_dump(mode="json"),
            "normalized": False,
            "source_video_clock": clock_method,
            "proxy_has_timecode": bool(proxy and timecode),
            "decoded_stream_ends": {
                str(stream["index"]): rational(max(ends)).model_dump() for stream, _, ends in clocks
            },
            "timestamp_repair_policy": "reject missing or nonmonotonic decoded PTS",
            "proxy_video_time_base": rational(proxy_base).model_dump() if proxy_base else None,
            "proxy_video_pts": proxy_pts,
            "proxy_video_end": rational(max(proxy_ends)).model_dump() if proxy_ends else None,
            "proxy_video_to_source": [
                {"proxy_pts": b, "source_pts": a} for a, b in zip(clocks[0][1], proxy_pts)
            ],
            "audio_sample_zero_common_seconds": {"numerator": 0, "denominator": 1},
            "audio_sample_time_base": {"numerator": 1, "denominator": 16000},
            "audio_gap_policy": (
                "insert silence at decoded timestamp gaps; align overlaps of at most one input "
                "sample to the next PTS; reject larger overlaps"
            ),
            "audio_gaps": [
                {
                    "start_common_seconds": rational(previous_end - origin).model_dump(),
                    "end_common_seconds": rational(
                        point * Fraction(stream["time_base"]) - origin
                    ).model_dump(),
                }
                for stream, points, ends in clocks
                if stream["codec_type"] == "audio"
                for previous_end, point in zip(ends, points[1:])
                if point * Fraction(stream["time_base"]) > previous_end
            ],
        }
        (temporary / "media-manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        remaining(deadline_at)
        for path in temporary.iterdir():
            if path.name != "media-manifest.json":
                path.replace(work_dir / path.name)
        (temporary / "media-manifest.json").replace(work_dir / "media-manifest.json")
        return result
