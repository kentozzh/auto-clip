import subprocess
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from types import SimpleNamespace

import av
import pytest

from auto_clip.enhanced.frame_samples import sample_event
from auto_clip.media.timeline import rational
from tests.fixtures.build_media import build_media


def _video(*args):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)],
        check=True, capture_output=True, timeout=20,
    )


def _parts(source, rotation=0, sar=1, cut=15000, output_ms=1000, duration=5000):
    with av.open(str(source)) as container:
        video = container.streams.video[0]
        origin = video.start_time * video.time_base
        base = video.time_base
        stream = SimpleNamespace(
            kind="video", width=video.width, height=video.height,
            rotation_degrees=rotation, sample_aspect_ratio=rational(sar),
        )
    media = SimpleNamespace(
        source=SimpleNamespace(path=source, sha256="a" * 64, streams=[stream]),
        timeline=SimpleNamespace(common_origin=rational(origin)),
    )
    part = SimpleNamespace(
        source_hash=media.source.sha256, source_start_ms=cut, source_end_ms=cut + duration,
        source_start_pts=rational((origin + Fraction(cut, 1000)) / base),
        source_end_pts=rational((origin + Fraction(cut + duration, 1000)) / base),
        source_time_base=rational(base), output_start_ms=output_ms,
        output_end_ms=output_ms + duration,
    )
    return media, part


@pytest.fixture(scope="module")
def movies(tmp_path_factory):
    folder = tmp_path_factory.mktemp("frames")
    source = build_media(
        folder / "source.mov", vfr=True, offset=True, duration=21, audio=False, sar="2/1",
    )
    output = folder / "render.mp4"
    _video(
        "-i", source, "-vf", "trim=start=14:end=20,setpts=PTS-STARTPTS,"
        "scale=160:44,setsar=1,pad=160:90:(ow-iw)/2:(oh-ih)/2,fps=30", output,
    )
    return output, source


def _sample(output, media, part, start, end):
    deadline = datetime.now(UTC) + timedelta(seconds=10)
    return sample_event(output, media, part, start, end, deadline)


def test_review_reuses_decoders_with_exact_frames_across_seeks(fast_cuts, monkeypatch):
    from auto_clip.enhanced import frame_samples

    source, output = fast_cuts
    media, part = _parts(source, cut=1000, output_ms=1067, duration=3000)
    spans = [(1110, 1900), (1910, 2020), (2050, 2710), (3510, 4000), (1300, 2050)]
    expected = [_sample(output, media, part, a, b) for a, b in spans]
    assert all(r["status"] == "matched" for r in expected)
    opened = []
    original = av.open

    def counted(*args, **kwargs):
        opened.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(av, "open", counted)
    deadline = datetime.now(UTC) + timedelta(seconds=10)
    with frame_samples.FrameReaders() as readers:
        results = [sample_event(output, media, part, a, b, deadline, readers=readers)
                   for a, b in spans]
    assert results == expected
    assert opened == [str(output), str(source)]


def test_shared_reader_does_not_extend_eof_or_lose_vfr_points(movies):
    from auto_clip.enhanced import frame_samples

    _, source = movies
    deadline = datetime.now(UTC) + timedelta(seconds=10)
    groups = [[Fraction(t, 1000) for t in times]
              for times in ((5100, 5310), (5310, 5320), (25990, 27000), (5200, 5600))]

    def timestamps(result):
        return [s[0] if s else None for s in result[1]]

    expected = [timestamps(frame_samples._frames(source, g, deadline)) for g in groups]
    assert expected[2][-1] is None
    with frame_samples.FrameReaders() as readers:
        assert [timestamps(readers.read(source, g, deadline)) for g in groups] == expected


@pytest.fixture(scope="module")
def fast_cuts(tmp_path_factory):
    # Adjacent frames always differ. The output contains two extra prefix
    # frames, so source frame 30 appears at 32/30 s (1067 ms in the edit map).
    folder = tmp_path_factory.mktemp("frame_clock")
    source, output = folder / "source.mp4", folder / "clip.mp4"
    _video("-f", "lavfi", "-i", "color=black:s=96x64:r=30:d=4",
           "-vf", "geq=lum='32+90*mod(N,3)':cb=128:cr=128", source)
    _video("-i", source, "-vf", "tpad=start=2,fps=30", output)
    return source, output


@pytest.mark.parametrize("offset_ms", [1067, 1069])
def test_rounded_edit_start_maps_to_exact_rendered_frame(fast_cuts, offset_ms):
    source, output = fast_cuts
    media, part = _parts(source, cut=1000, output_ms=offset_ms, duration=3000)
    result = _sample(output, media, part, 1200, 2400)
    assert result["matches"] == 5, result
    for frame in result["frames"]:
        assert frame["source_ms"] == pytest.approx(frame["output_ms"] - 2000 / 30, abs=.001)


@pytest.mark.parametrize("wrong_offset", [1033, 1100])
def test_one_frame_shift_cannot_be_rescued_by_a_matching_neighbour(fast_cuts, wrong_offset):
    source, output = fast_cuts
    media, part = _parts(source, cut=1000, output_ms=wrong_offset, duration=3000)
    result = _sample(output, media, part, 1200, 2400)
    assert result["status"] == "mismatch" and result["matches"] == 0


def test_real_vfr_offset_and_aspect_ratio(movies):
    output, source = movies
    media, part = _parts(source, sar=2)
    assert media.timeline.common_origin == rational(5)
    result = _sample(output, media, part, 15100, 18700)
    assert result["status"] == "matched", result
    assert result["matches"] == 5
    for frame in result["frames"]:
        assert frame["source_ms"] <= frame["expected_source_ms"] < frame["source_ms"] + 201
        assert frame["expected_source_ms"] == pytest.approx(frame["output_ms"] + 14000)
        assert frame["mae"] <= 12


def test_mapped_to_wrong_shot_is_a_mismatch(movies):
    output, source = movies
    media, part = _parts(source, sar=2, cut=16000, output_ms=0)
    result = _sample(output, media, part, 16000, 17700)
    assert result["status"] == "mismatch" and result["matches"] == 0


def test_repeated_low_fps_frame_does_not_count_as_five_matches(movies):
    output, source = movies
    media, part = _parts(source, sar=2)
    result = _sample(output, media, part, 16400, 16590)
    assert result["status"] == "insufficient"
    assert result["matches"] <= 1


def test_missing_file_invalid_range_or_expired_deadline_cannot_pass(movies):
    output, source = movies
    media, part = _parts(source, sar=2)
    assert _sample(output, media, part, 14999, 17000)["status"] == "insufficient"
    missing = _sample(output.with_name("absent.mp4"), media, part, 15000, 17000)
    assert missing["status"] == "insufficient" and "absent" not in str(missing)
    late = sample_event(output, media, part, 15000, 17000, datetime.now(UTC))
    assert late["status"] == "insufficient" and late["reason"] == "job_deadline_exceeded"
    part.source_hash = "b" * 64
    assert _sample(output, media, part, 15000, 17000)["status"] != "matched"


@pytest.mark.parametrize("angle,transform", [(90, "transpose=clock"), (270, "transpose=cclock")])
def test_asymmetric_rotated_video(tmp_path, angle, transform):
    source, output = tmp_path / "test.mp4", tmp_path / "clip.mp4"
    _video("-f", "lavfi", "-i", "testsrc2=size=160x90:rate=5:duration=3", source)
    _video("-i", source, "-vf", f"{transform},fps=30", output)
    media, part = _parts(source, rotation=angle, cut=0, output_ms=0, duration=3000)
    assert _sample(output, media, part, 0, 3000)["status"] == "matched"
    media.source.streams[0].rotation_degrees = 360 - angle
    assert _sample(output, media, part, 0, 3000)["status"] == "mismatch"
