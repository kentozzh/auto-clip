"""Deterministic low-resolution fixtures built by the installed FFmpeg."""

import os
import subprocess
from pathlib import Path


def build_media(
    path: Path,
    *,
    vfr=False,
    offset=False,
    audio=True,
    duration=32,
    video_delay=0,
    audio_delay=0,
    sar="1/1",
    fps=10,
) -> Path:
    # Video cut at 16 s; VFR preserves a 10 Hz first half and 5 Hz second half.
    graph = "drawbox=x=0:y=0:w=iw:h=ih:color=blue:t=fill:enable='gte(t,16)'"
    if vfr:
        graph += ",select='lt(t,16)+gte(t,16)*not(mod(n,2))'"
    graph += ",setpts=PTS+5/TB" if offset else ""
    if video_delay:
        graph += f",setpts=PTS+{video_delay}/TB"
    graph += f",setsar={sar}"
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=red:s=160x90:r={fps}:d={duration}",
    ]
    if audio:
        # Two seconds of leading silence plus an identifiable sinusoid.
        args += [
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc=if(lt(t\\,2)\\,0\\,0.3*sin(2*PI*440*t)):s=16000:d={duration - 2 if offset else duration}",
        ]
    args += [
        "-map",
        "0:v:0",
        "-vf",
        graph,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-fps_mode",
        "passthrough",
    ]
    if audio:
        args += [
            "-map",
            "1:a:0",
            "-af",
            "asetpts=PTS+7/TB" if offset else f"asetpts=PTS+{audio_delay}/TB",
            "-c:a",
            "pcm_s16le",
        ]
    args += ["-avoid_negative_ts", "disabled", "-f", "mov", str(path)]
    subprocess.run(args, check=True, capture_output=True, timeout=30)
    return path


def build_speech_media(path: Path) -> Path:
    """Generate English speech locally using the fixed Windows David voice."""
    speech = path.with_name("synthetic-speech.wav")
    script = """
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.SelectVoice('Microsoft David Desktop')
$voice.Rate = 0
$voice.SetOutputToWaveFile($env:AUTO_CLIP_FIXTURE_WAV)
$voice.Speak('Wait. You promised to tell me the truth. Why did you hide the letter from me? I trusted you.')
$voice.Dispose()
"""
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        env=os.environ | {"AUTO_CLIP_FIXTURE_WAV": str(speech.resolve())},
        check=True,
        capture_output=True,
        timeout=30,
    )
    video = build_media(path.with_name("speech-video.mov"), audio=False)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-i",
            str(speech),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-af",
            "adelay=4000:all=1,apad,atrim=duration=32",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return path


def build_audio_discontinuity(path: Path, *, shift_seconds: float) -> Path:
    """AAC retains a real packet-clock gap/overlap after 16s; PCM MOV collapses it."""
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=160x90:r=10:d=32",
            "-f",
            "lavfi",
            "-i",
            (
                "aevalsrc=if(between(t\\,4\\,4.5)+between(t\\,20\\,20.5)\\,"
                "0.7*sin(2*PI*440*t)\\,0):s=16000:d=32"
            ),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-bf",
            "0",
            "-af",
            f"asetpts=PTS+if(gte(T\\,16)\\,{shift_seconds}/TB\\,0)",
            "-c:a",
            "aac",
            "-aac_coder",
            "fast",
            "-b:a",
            "64k",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return path


def corrupt_video_timestamps(path: Path) -> None:
    """Set the MOV video decoding-time deltas to zero (no recoverable clock)."""
    content = bytearray(path.read_bytes())
    marker = content.index(b"stts")
    count = int.from_bytes(content[marker + 8 : marker + 12], "big")
    for entry in range(count):
        start = marker + 16 + entry * 8
        content[start : start + 4] = b"\0\0\0\0"
    path.write_bytes(content)


def extend_last_video_frame(path: Path) -> None:
    """Make the final CFR fixture frame last 300ms using real MOV timing tables."""
    modified = False

    def rewrite(data):
        nonlocal modified
        result = bytearray()
        offset = 0
        while offset < len(data):
            size = int.from_bytes(data[offset : offset + 4], "big")
            kind = data[offset + 4 : offset + 8]
            assert size >= 8
            payload = data[offset + 8 : offset + size]
            if kind in {b"moov", b"trak", b"mdia", b"minf", b"stbl"}:
                payload = rewrite(payload)
            elif kind == b"stts" and not modified:
                assert int.from_bytes(payload[4:8], "big") == 1
                count = int.from_bytes(payload[8:12], "big")
                delta = int.from_bytes(payload[12:16], "big")
                payload = (
                    payload[:4]
                    + (2).to_bytes(4, "big")
                    + (count - 1).to_bytes(4, "big")
                    + delta.to_bytes(4, "big")
                    + (1).to_bytes(4, "big")
                    + (delta * 3).to_bytes(4, "big")
                )
                modified = True
            result += (len(payload) + 8).to_bytes(4, "big") + kind + payload
            offset += size
        return result

    path.write_bytes(rewrite(path.read_bytes()))
