"""Everything that touches video files. A thin layer over ffmpeg."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

FRAME = (1280, 720)  # every screen position in a profile is measured on a frame this size
VIDEO = {".mp4", ".webm", ".mov", ".mkv", ".m4v"}
HDR_WHITE = 280.0  # nits. This and the soft end below give what the PS5 itself puts in a normal screenshot


class MediaError(RuntimeError):
    pass


def no_access(path: str | Path) -> MediaError:
    return MediaError(
        f"This computer does not let the program read {path}. On a Mac, allow it under System Settings, "
        "Privacy & Security, Files and Folders, for the app you started the program in (for example Terminal)."
    )


def videos(path: str | Path) -> list[Path]:
    """The file itself, or every video in a folder."""
    path = Path(path).expanduser()
    try:
        if path.is_dir():
            # On pen drives macOS leaves small hidden files with names like "._clip.webm" next to the real ones.
            found = sorted(f for f in path.iterdir() if f.suffix.lower() in VIDEO and not f.name.startswith("."))
            if not found:
                raise MediaError(f"There are no videos in {path}")
            return found
        if path.is_file():
            return [path]
    except PermissionError:
        raise no_access(path) from None
    raise MediaError(f"There is no file or folder at {path}")


def missing(path: str | Path) -> str:
    """Why a recording cannot be opened now. Empty when it can."""
    path = Path(path)
    if path.is_file():
        return ""
    if path.parts[1:2] == ("Volumes",) and len(path.parts) > 3 and not Path(*path.parts[:3]).exists():
        return f"Plug in “{path.parts[2]}” to watch this recording or cut clips from it."
    return "The file is no longer where it was. Add it again from its new place."


@cache
def ffmpeg() -> str:
    """The ffmpeg on this computer, or the copy that comes with the project."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    done = subprocess.run([ffmpeg(), "-hide_banner", "-nostdin", *args], capture_output=True, cwd=_folder())
    if check and done.returncode:
        raise MediaError(done.stderr.decode("utf8", "replace").strip()[-800:] or "ffmpeg failed")
    return done


@dataclass
class Video:
    path: Path
    seconds: float
    fps: float
    width: int
    height: int
    has_audio: bool
    hlg: bool  # a kind of HDR this program cannot convert. The PS5 makes the other kind, see hdr_to_normal()
    codec: str
    gaps: list[tuple[float, float]] = field(default_factory=list)

    @property
    def widescreen(self) -> bool:
        return abs(self.width / self.height - 16 / 9) < 0.03


def _about(path: str) -> tuple[str, str, int, int]:
    """What ffmpeg says about a file: everything, the line about the picture, and its size."""
    return _read_about(path, os.stat(path).st_mtime_ns)


@cache
def _read_about(path: str, _changed: int) -> tuple[str, str, int, int]:
    text = _run(["-i", path], check=False).stderr.decode("utf8", "replace")
    stream = next(
        (
            line
            for line in text.splitlines()
            if "Stream #" in line and " Video: " in line and "attached pic" not in line
        ),
        None,
    )
    if not stream:
        raise MediaError(f"{Path(path).name} has no video in it")
    size = re.search(r"[ ,](\d{2,5})x(\d{2,5})[ ,\[]", stream)
    if not size:
        raise MediaError(f"Could not read the picture size of {Path(path).name}")
    return text, stream, int(size[1]), int(size[2])


def probe(path: str | Path) -> Video:
    """Length, frame rate, size, sound, and any holes in the timeline."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise MediaError(f"No such file: {path}")
    text, stream, width, height = _about(str(path))
    height = _real_height(width, height)
    rate = re.search(r"([\d.]+)(k?) fps", stream) or re.search(r"([\d.]+)(k?) tbr", stream)
    fps = float(rate[1]) * (1000 if rate[2] else 1) if rate else 30.0
    turned = re.search(r"rotation of (-?[\d.]+) degrees", text)
    if turned and round(abs(float(turned[1]))) in (90, 270):
        width, height = height, width

    times = _packet_times(path)
    if len(times) == 0:
        raise MediaError(f"{path.name} has no readable frames")
    frame = 1 / fps if fps else 0.033
    return Video(
        path=path,
        seconds=round(float(times[-1] - times[0]) + frame, 3),
        fps=fps,
        width=width,
        height=height,
        has_audio=" Audio: " in text,
        hlg="arib-std-b67" in stream,
        codec=re.search(r"Video: (\w+)", stream)[1],
        gaps=_gaps(times - times[0], frame),
    )


def _real_height(width: int, height: int) -> int:
    """The PS5 writes 1088 lines for a picture of 1080. The last eight are only filling."""
    wanted = width * 9 // 16
    return wanted if wanted < height <= wanted * 1.012 else height


@cache
def _folder() -> str:
    """Where ffmpeg runs. The colour table lies there, so its name needs no quoting inside a filter."""
    folder = Path(tempfile.gettempdir()) / f"gsearch-{os.getuid() if hasattr(os, 'getuid') else 'user'}"
    folder.mkdir(mode=0o700, exist_ok=True)
    return str(folder)


def hdr_to_normal(signal: np.ndarray) -> np.ndarray:
    """HDR colours as the PS5 records them (PQ, BT.2020, 0 to 1) to normal ones (sRGB, 0 to 1).

    Checked against three screenshots the console had saved in both forms: 1.7 of 255 off on average.
    """
    p = np.power(np.clip(signal, 0, 1), 1 / 78.84375)
    nits = 10000 * np.power(np.maximum(p - 0.8359375, 0) / (18.8515625 - 18.6875 * p), 1 / 0.1593017578125)
    wide_to_normal = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])
    light = np.maximum(nits @ wide_to_normal.T, 0) / HDR_WHITE
    knee = 0.75  # above this, highlights get softer instead of all turning white at once
    light = np.where(light <= knee, light, knee + (1 - knee) * (1 - np.exp(-(light - knee) / (1 - knee))))
    return np.where(light <= 0.0031308, 12.92 * light, 1.055 * np.power(np.maximum(light, 1e-9), 1 / 2.4) - 0.055)


@cache
def _colour_table(points: int = 49) -> str:
    """The same conversion as a table that every ffmpeg can use, whatever it was built with."""
    name = f"hdr-{points}-1.cube"
    path = Path(_folder()) / name
    if not path.exists():
        axis = np.linspace(0, 1, points)
        blue, green, red = np.meshgrid(axis, axis, axis, indexing="ij")
        table = hdr_to_normal(np.stack([red, green, blue], axis=-1).reshape(-1, 3))
        part = path.with_suffix(f".{os.getpid()}.part")
        rows = "\n".join(f"{r:.5f} {g:.5f} {b:.5f}" for r, g, b in table)
        part.write_text(f"LUT_3D_SIZE {points}\n{rows}\n")
        part.replace(path)
    return name


def _normal(path: str, width: int, height: int, *, first: tuple[str, ...] = (), last: str = "") -> str:
    """The filters that turn a recording into a normal picture of this size: no filling lines and no HDR."""
    _, stream, wide, high = _about(path)
    chain = list(first)
    if (real := _real_height(wide, high)) != high:
        chain[:0] = [f"crop={wide}:{real}:0:0", "setsar=1"]
    if "smpte2084" in stream:
        chain.append(f"scale={width}:{height}:flags=area:in_color_matrix=bt2020:out_range=pc")
        chain.append(f"format=gbrp12le,lut3d={_colour_table()}")
        if last == "yuv420p":
            chain.append("scale=out_color_matrix=bt709:out_range=tv")
    else:
        chain.append(f"scale={width}:{height}:flags=area")
    return ",".join([*chain, f"format={last}"] if last else chain)


def _packet_times(path: Path) -> np.ndarray:
    """When each frame is shown, without decoding the picture (fast even for an hour)."""
    done = _run(["-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "-"], check=False)
    base, times = 1.0, []
    for line in done.stdout.decode("ascii", "replace").splitlines():
        if line.startswith("#tb 0:"):
            top, bottom = line.split(":")[1].strip().split("/")
            base = int(top) / int(bottom)
        elif line and line[0] != "#":
            times.append(int(line.split(",")[2]) * base)
    return np.sort(np.array(times))


def _gaps(times: np.ndarray, frame: float, longer_than: float = 1.0) -> list[tuple[float, float]]:
    """Places where the recording stops and starts again."""
    if len(times) < 2:
        return []
    jumps = np.flatnonzero(np.diff(times) > max(longer_than, 5 * frame))
    return [(round(float(times[i] + frame), 3), round(float(times[i + 1]), 3)) for i in jumps]


def fingerprint(path: str | Path) -> str:
    """Same file, same fingerprint, wherever it is stored. Reads 16 MB, not the whole file."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    block, pieces = 1 << 20, 16
    try:
        with path.open("rb") as file:
            for i in range(pieces):
                file.seek(max(0, (size - block) * i // (pieces - 1)))
                digest.update(file.read(block))
    except PermissionError:
        raise no_access(path) from None
    return digest.hexdigest()


@cache
def _fast_decoder(path: str) -> tuple[str, ...]:
    """Use the Mac's video chip when it can read this file."""
    if platform.system() != "Darwin":
        return ()
    option = ("-hwaccel", "videotoolbox")
    test = _run(["-v", "error", *option, "-i", path, "-t", "1", "-an", "-f", "null", "-"], check=False)
    return option if test.returncode == 0 and not test.stderr.strip() else ()


def frames(
    path: str | Path, start: float, end: float, fps: float = 5, size: tuple[int, int] = FRAME
) -> Iterator[tuple[float, np.ndarray]]:
    """The picture on screen at start, start + 1/fps, and so on. Yields (time, BGR picture)."""
    width, height = size
    path = str(Path(path).absolute())
    # round=up picks the last frame shown at or before each moment, so times are exact.
    chain = _normal(path, width, height, first=(f"fps={fps}:start_time=0:round=up",))
    command = [
        ffmpeg(),
        "-v",
        "error",
        "-nostdin",
        *_fast_decoder(path),
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{end - start:.3f}",
        "-i",
        path,
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-vf",
        chain,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, bufsize=1 << 22, cwd=_folder())
        count, total = width * height * 3, int(round((end - start) * fps))
        try:
            for n in range(total):
                data = process.stdout.read(count)
                if len(data) < count:
                    break
                yield start + n / fps, np.frombuffer(data, np.uint8).reshape(height, width, 3)
            else:
                process.stdout.close()
                process.wait()
                return
            process.wait()
            if process.returncode:
                errors.seek(0)
                raise MediaError(errors.read().decode("utf8", "replace").strip()[-800:])
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def sound(path: str | Path, start: float, end: float, rate: int = 16000) -> np.ndarray:
    """The sound between two moments as one channel of numbers between -1 and 1."""
    done = _run(
        [
            "-v",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{end - start:.3f}",
            "-i",
            str(Path(path).absolute()),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-f",
            "s16le",
            "-",
        ]
    )
    return np.frombuffer(done.stdout, np.int16).astype(np.float32) / 32768


@cache
def _encoders() -> list[list[str]]:
    """Ways to write video, best first. On a Mac the video chip is several times faster than the processor."""
    known = _run(["-encoders"], check=False).stdout.decode("utf8", "replace")
    choices = [["libx264", "-preset", "veryfast", "-crf", "21"], ["libopenh264", "-b:v", "6M"], ["mpeg4", "-q:v", "4"]]
    chip = ["h264_videotoolbox", "-b:v", "12M"]
    choices = [chip, *choices] if platform.system() == "Darwin" else choices
    out = [["-c:v", *c] for c in choices if f" {c[0]} " in known]
    if not out:
        raise MediaError("This ffmpeg cannot write video")
    return out


def cut(
    path: str | Path,
    start: float,
    end: float,
    out: str | Path,
    *,
    height: int | None = None,
    fps: float | None = None,
    kbps: int | None = None,
    quick: bool = False,
) -> Path:
    """Saves one piece of a recording as an mp4 that starts exactly at `start`. `kbps` keeps it small enough to send,
    `quick` trades some quality for speed."""
    path, out, start = str(Path(path).absolute()), Path(out).absolute(), max(0.0, start)
    out.parent.mkdir(parents=True, exist_ok=True)
    first = (f"fps={fps}",) if fps else ()
    *_, wide, high = _about(path)
    filters = _normal(path, -2, height or _real_height(wide, high) // 2 * 2, first=first, last="yuv420p")
    colours = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    part = out.with_name(f".{out.stem}.{os.getpid()}.{threading.get_ident()}.part.mp4")
    audio = ["-map", "0:a:0?", "-c:a", "aac", *(["-b:a", "48k", "-ac", "1"] if kbps else ["-b:a", "160k", "-ac", "2"])]
    limit = ["-b:v", f"{kbps}k", "-maxrate", f"{kbps * 3 // 2}k", "-bufsize", f"{kbps * 3}k"] if kbps else []
    problem = None
    for encoder in _encoders():
        if quick and encoder[1] == "libx264":
            encoder = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "24"]
        if kbps:
            encoder = [*encoder[:4], *limit] if encoder[1] == "libx264" else [*encoder[:2], *limit]
        try:
            _run(
                [
                    "-v",
                    "error",
                    "-y",
                    *_fast_decoder(path),
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{end - start:.3f}",
                    "-i",
                    path,
                    "-map",
                    "0:v:0",
                    *audio,
                    "-vf",
                    filters,
                    *(colours if "lut3d" in filters else []),
                    *encoder,
                    "-movflags",
                    "+faststart",
                    str(part),
                ]
            )
            part.replace(out)
            return out
        except MediaError as bad:  # for example a video chip that is busy or missing
            problem = bad
            part.unlink(missing_ok=True)
    raise problem


def still(path: str | Path, at: float, width: int = 960, *, best: bool = False) -> bytes:
    """One picture as a jpeg, or without any loss when it has to be the best."""
    done = _run(
        [
            "-v",
            "error",
            "-ss",
            f"{max(0, at):.3f}",
            "-i",
            str(Path(path).absolute()),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-vf",
            _normal(str(Path(path).absolute()), width, -2),
            *(["-c:v", "png"] if best else ["-c:v", "mjpeg", "-q:v", "4"]),
            "-f",
            "image2pipe",
            "-",
        ]
    )
    if not done.stdout:
        raise MediaError("There is no picture at that moment")
    return done.stdout
