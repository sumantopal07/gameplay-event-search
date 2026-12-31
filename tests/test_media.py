"""Times have to be right to the frame, because everything else is built on them."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from gameplay_search import media
from gameplay_search.indexer import cut_parts


def numbered(path, fps, seconds, *extra):
    """A video in which every frame shows its own number as black and white stripes."""
    process = subprocess.Popen(
        [
            media.ffmpeg(),
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            "320x180",
            "-r",
            str(fps),
            "-i",
            "-",
            *media._encoders()[-1 if fps == 24 else 0],
            "-pix_fmt",
            "yuv420p",
            *extra,
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    for i in range(int(eval(str(fps)) * seconds)):
        picture = np.zeros((180, 320), np.uint8)
        for bit in range(16):
            if i >> bit & 1:
                picture[40:140, bit * 20 : bit * 20 + 20] = 255
        process.stdin.write(picture.tobytes())
    process.stdin.close()
    assert process.wait() == 0
    return path


def number(frame):
    return sum(1 << bit for bit in range(16) if frame[360, (bit * 20 + 10) * 4, 0] > 127)


@pytest.mark.parametrize("fps", ["60", "30000/1001", "30"])
def test_frame_times_are_exact(tmp_path, fps):
    path, rate = numbered(tmp_path / "n.mp4", fps, 20), eval(fps)
    for start, end in ((0, 6), (7.3, 12)):
        got = list(media.frames(path, start, end, 5))
        assert len(got) == round((end - start) * 5)
        for t, frame in got:
            assert -0.5 / rate < t - number(frame) / rate < 1 / rate + 0.5 / rate


def test_a_cut_starts_at_the_right_frame(tmp_path):
    path = numbered(tmp_path / "n.mp4", "60", 20)
    out = media.cut(path, 7.5, 9.5, tmp_path / "clips" / "c.mp4")
    first = next(iter(media.frames(out, 0, 0.2, 5)))[1]
    assert abs(number(first) - 450) <= 1
    assert abs(media.probe(out).seconds - 2) < 0.05
    assert [p.name for p in out.parent.iterdir()] == ["c.mp4"]


def test_probe(recording):
    video = media.probe(recording)
    assert (video.width, video.height, video.has_audio, video.gaps, video.hlg) == (1280, 720, True, [], False)
    assert video.seconds == pytest.approx(40, abs=0.05) and video.fps == 30


def test_a_hole_is_noticed(tmp_path):
    numbered(tmp_path / "a.mp4", "30", 4)
    numbered(tmp_path / "b.mp4", "30", 6)
    (tmp_path / "list").write_text("ffconcat version 1.0\nfile a.mp4\nduration 24\nfile b.mp4\n")
    holed = tmp_path / "holed.mkv"
    media._run(["-y", "-f", "concat", "-i", str(tmp_path / "list"), "-c", "copy", str(holed)])
    (hole,) = media.probe(holed).gaps
    assert hole[0] == pytest.approx(4, abs=0.2) and hole[1] == pytest.approx(24, abs=0.2)


def hdr_recording(path, picture):
    """The picture as the PS5 would record it in HDR, with its eight extra lines at the bottom."""
    light = np.where(picture <= 0.04045, picture / 12.92, ((picture + 0.055) / 1.055) ** 2.4)
    light = np.where(light <= 0.75, light, 0.75 - 0.25 * np.log(np.maximum(1 - (light - 0.75) / 0.25, 1e-3)))
    to_wide = np.linalg.inv([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])
    nits = np.maximum(light * media.HDR_WHITE @ to_wide.T, 0) / 10000
    p = nits**0.1593017578125
    signal = ((0.8359375 + 18.8515625 * p) / (1 + 18.6875 * p)) ** 78.84375
    signal = np.concatenate([signal, np.repeat(signal[-1:], 8, axis=0)])
    raw = (signal * 65535).astype(np.uint16).tobytes() * 10
    size = f"{picture.shape[1]}x{picture.shape[0] + 8}"
    tags = "-colorspace bt2020nc -color_primaries bt2020 -color_trc smpte2084 -color_range pc"
    subprocess.run(
        [media.ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", size, "-r", "5", "-i", "-"]
        + ["-vf", "scale=out_color_matrix=bt2020:out_range=pc", "-pix_fmt", "yuv420p10le", "-c:v", "ffv1"]
        + [*tags.split(), str(path)],
        input=raw,
        check=True,
    )
    return path


def test_hdr_looks_like_a_normal_recording(tmp_path):
    colours = [(1, 1, 1), (0.9, 0.9, 0.9), (0.43, 0.43, 0.43), (0.1, 0.1, 0.1), (0, 0, 0), (0.8, 0.15, 0.15)]
    colours += [(0.2, 0.3, 0.8), (0.9, 0.7, 0.2)]
    picture = np.zeros((1080, 1920, 3))
    for i, colour in enumerate(colours):
        picture[:, i * 240 : i * 240 + 240] = colour
    path = hdr_recording(tmp_path / "it's hdr, 1080p.mkv", picture)
    video = media.probe(path)
    assert (video.width, video.height, video.widescreen, video.hlg) == (1920, 1080, True, False)
    clip = media.cut(path, 0, 1.8, tmp_path / "clip.mp4")
    assert (media.probe(clip).width, media.probe(clip).height) == (1920, 1080)
    for source in (path, clip):
        _, frame = next(iter(media.frames(source, 0, 0.2, 5)))
        for i, colour in enumerate(colours):
            middle = frame[100:-100, i * 160 + 40 : i * 160 + 120].reshape(-1, 3).mean(0)[::-1]
            assert np.abs(middle - np.array(colour) * 255).max() < 6, (source, colour, middle)
    assert media.still(path, 0.5)[:2] == b"\xff\xd8"


def test_files_that_are_not_videos(tmp_path):
    (tmp_path / "notes.mp4").write_text("hello")
    with pytest.raises(media.MediaError):
        media.probe(tmp_path / "notes.mp4")
    with pytest.raises(media.MediaError):
        media.probe(tmp_path / "missing.mp4")


def test_fingerprint_follows_the_content(tmp_path):
    a, b, c = (tmp_path / n for n in "abc")
    a.write_bytes(bytes(3_000_000))
    b.write_bytes(bytes(3_000_000))
    c.write_bytes(bytes(2_999_999) + b"x")
    assert media.fingerprint(a) == media.fingerprint(b) != media.fingerprint(c)


def test_sound_is_as_long_as_asked(recording):
    assert len(media.sound(recording, 5, 12.5)) == pytest.approx(7.5 * 16000, abs=400)


@pytest.mark.parametrize("hours, parts", [(0.2, 1), (1, 1), (1.01, 1), (1.5, 2), (3.4, 4)])
def test_long_recordings_are_read_in_parts(hours, parts):
    cut = cut_parts(hours * 3600)
    assert len(cut) == parts and cut[0][0] == 0 and cut[-1][2] == hours * 3600
    for (_, _, end), (start, own, _) in zip(cut, cut[1:]):
        assert own == end and start == own - 30
    assert all(end - own <= 3660 for _, own, end in cut)


def test_a_folder_gives_its_videos(tmp_path):
    for name in ("b.webm", "a.MP4", "._a.MP4", "notes.txt"):  # macOS leaves "._" files on pen drives
        (tmp_path / name).write_bytes(b"x")
    assert [f.name for f in media.videos(tmp_path)] == ["a.MP4", "b.webm"]
    assert media.videos(tmp_path / "b.webm") == [tmp_path / "b.webm"]
    (tmp_path / "empty").mkdir()
    for wrong, says in (("empty", "no videos in"), ("nowhere.mp4", "no file or folder at")):
        with pytest.raises(media.MediaError, match=says):
            media.videos(tmp_path / wrong)


def test_a_mac_that_does_not_let_us_in(tmp_path, monkeypatch):
    def locked(*_):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(Path, "iterdir", locked)
    with pytest.raises(media.MediaError, match="Privacy & Security"):
        media.videos(tmp_path)
    file = tmp_path / "a.mp4"
    file.write_bytes(b"x")
    monkeypatch.setattr(Path, "open", locked)
    with pytest.raises(media.MediaError, match="Privacy & Security"):
        media.fingerprint(file)
