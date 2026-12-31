"""Makes a pretend gameplay recording with an exact answer key.

It draws the same stars, banners and notes in the same places as GTA 6 over a moving street, and adds
bangs, gunfire and crashes. It is for testing the reading, the rules and the search. It says nothing
about how well a video model recognises a real crash.
"""

from __future__ import annotations

import json
import math
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import media
from .stars import HALF, SIZE, UP, _star

FPS, RATE = 30, 16000
WHITE, GREY, RED = (178, 178, 178), (93, 93, 93), (25, 25, 57)  # measured on real footage, BGR
HOT = (52, 52, 136)  # the outline of a star when the area is still hot


@dataclass
class Script:
    """What happens when. Times are seconds."""

    seconds: float
    stars: list[tuple[float, float, int, str]] = field(default_factory=list)  # from, to, how many, colour
    banners: list[tuple[float, float, str]] = field(default_factory=list)
    notes: list[tuple[float, float, str]] = field(default_factory=list)
    sounds: list[tuple[float, str]] = field(default_factory=list)  # crash, explosion, shootout, splash
    cutscenes: list[tuple[float, float]] = field(default_factory=list)
    truth: list[tuple[str, float, float]] = field(default_factory=list)  # event, start, end
    seed: int = 1


def story() -> Script:
    """Four and a half minutes with every kind of ending and a few traps."""
    s = Script(270)
    # 1. a crime, a chase, an escape, and a crash right after it
    s.notes.append((12.0, 15.6, "Crime reported"))
    s.stars += [
        (12.2, 16.0, 1, "hollow"),
        (16.0, 20.0, 1, "grey"),
        (20.0, 33.4, 2, "white"),
        (33.4, 41.0, 2, "blink"),
        (41.0, 47.0, 2, "red"),
    ]
    s.sounds += [(46.3, "crash")]
    s.truth += [
        ("crime_reported", 12.0, 15.6),
        ("wanted_start", 12.2, 12.2),
        ("wanted_up", 20.0, 20.0),
        ("police_chase", 20.0, 33.4),
        ("wanted_end", 41.0, 41.0),
        ("escaped_police", 41.0, 41.0),
        ("crash", 46.3, 46.3),
    ]
    # trap: one frame of noise that looks like nothing, a short grey star that is only there for 0.2 s
    s.stars.append((58.0, 58.2, 1, "grey"))
    # 2. three stars, a shootout, an explosion, busted
    s.stars += [(72.0, 80.0, 3, "white"), (80.0, 96.4, 3, "white")]
    s.sounds += [(76.0, "shootout"), (77.2, "shootout"), (78.6, "shootout"), (88.4, "explosion")]
    s.banners.append((98.0, 102.0, "busted"))
    s.truth += [
        ("wanted_start", 72.0, 72.0),
        ("police_chase", 72.0, 96.4),
        ("shootout", 76.0, 80.0),
        ("explosion", 88.4, 88.4),
        ("wanted_end", 96.4, 96.4),
        ("busted", 98.0, 102.0),
    ]
    # 3. a cutscene in the middle of a wanted level: the stars go away and come back
    s.stars += [
        (118.0, 126.0, 1, "white"),
        (136.0, 148.0, 1, "white"),
        (148.0, 156.0, 1, "blink"),
        (156.0, 158.0, 1, "red"),
    ]
    s.cutscenes.append((126.0, 136.0))
    s.truth += [
        ("wanted_start", 118.0, 118.0),
        ("police_chase", 118.0, 148.0),
        ("wanted_end", 156.0, 156.0),
        ("escaped_police", 156.0, 156.0),
    ]
    # 4. a mission goes wrong: into the water, failed
    s.sounds.append((176.5, "splash"))
    s.banners.append((182.0, 187.0, "FAILED"))
    s.truth += [("water_landing", 176.5, 176.5), ("mission_failed", 182.0, 187.0)]
    # 5. six stars, then wasted
    s.stars += [(204.0, 210.0, 4, "white"), (210.0, 214.0, 5, "white"), (214.0, 231.0, 6, "white")]
    s.banners.append((232.0, 236.4, "wasted"))
    s.sounds += [(226.0, "explosion")]
    s.truth += [
        ("wanted_start", 204.0, 204.0),
        ("wanted_up", 210.0, 210.0),
        ("wanted_up", 214.0, 214.0),
        ("police_chase", 204.0, 231.0),
        ("explosion", 226.0, 226.0),
        ("wanted_end", 231.0, 231.0),
        ("wasted", 232.0, 236.4),
    ]
    # 6. a crash long after everything else
    s.sounds.append((256.0, "crash"))
    s.truth.append(("crash", 256.0, 256.0))
    return s


class _Painter:
    def __init__(self, script: Script):
        self.s = script
        random = np.random.default_rng(script.seed)
        self.sky = self._sky(random)
        self.street = self._street(random)
        big = ImageFont.load_default(74)
        small = ImageFont.load_default(17)
        self.banner = {w: self._text(w, big) for *_, w in script.banners}
        self.note = {w: self._text(w, small) for *_, w in script.notes}
        self.fill, self.line = _star(8.2, 0.40), _star(8.0, 0.42) & ~_star(5.2, 0.42)
        self.ring = _star(11.2, 0.42)  # the dark outline, drawn under the star

    @staticmethod
    def _text(words: str, font) -> np.ndarray:
        box = font.getbbox(words)
        image = Image.new("L", (box[2] + 12, box[3] + 12))
        ImageDraw.Draw(image).text((6, 6 - box[1] // 2), words, font=font, fill=255)
        return np.asarray(image, np.float32) / 255

    @staticmethod
    def _sky(random) -> np.ndarray:
        noise = random.random((9, 20), np.float32)
        noise = cv2.resize(np.hstack([noise] * 4), (5120, 420), interpolation=cv2.INTER_CUBIC)[:, 1280:3840]
        blue = np.array([150, 120, 90], np.float32)
        return np.clip(blue + (noise[..., None] - 0.4) * 190, 0, 255).astype(np.uint8)

    @staticmethod
    def _street(random) -> np.ndarray:
        street = np.full((300, 1280, 3), 62, np.uint8)
        for _ in range(210):
            x, y, w, h = (
                random.integers(0, 1180),
                random.integers(0, 270),
                random.integers(6, 90),
                random.integers(3, 26),
            )
            cv2.rectangle(
                street, (int(x), int(y)), (int(x + w), int(y + h)), [int(c) for c in random.integers(20, 190, 3)], -1
            )
        return cv2.GaussianBlur(np.hstack([street, street]), (5, 5), 0)

    def background(self, t: float) -> np.ndarray:
        for a, b in self.s.cutscenes:
            if a <= t < b:  # a film: another picture every 1.6 s, black bars
                n = int((t - a) / 1.6)
                frame = np.full(
                    (720, 1280, 3), [(40, 60, 90), (120, 90, 40), (30, 30, 34), (90, 120, 140)][n % 4], np.uint8
                )
                cv2.circle(
                    frame,
                    (300 + 170 * (n % 5), 360 + int(8 * math.sin(t * 5))),
                    140,
                    (80 + 30 * (n % 5), 100, 160 - 20 * n),
                    -1,
                )
                frame[:80] = frame[-80:] = 0
                return frame
        shift = int(t * 90) % 1280
        bump = sum(
            18 * math.exp(-(t - at) * 5) * math.cos((t - at) * 40) for at, kind in self.s.sounds if 0 <= t - at < 1
        )
        frame = np.empty((720, 1280, 3), np.uint8)
        far = int(t * 22) % 1280
        frame[:420] = self.sky[:, far : far + 1280]
        frame[420:] = self.street[:, shift : shift + 1280]
        x, y = 560, int(470 + bump)
        cv2.rectangle(frame, (x, y), (x + 170, y + 90), (30, 30, 150), -1)
        cv2.rectangle(frame, (x + 25, y - 34), (x + 145, y), (60, 50, 40), -1)
        for at, kind in self.s.sounds:
            if kind == "explosion" and 0 <= t - at < 1.6:
                cv2.circle(frame, (840, 400), int(40 + 260 * (t - at)), (40, 150, 250), -1)
            if kind == "splash" and 0 <= t - at < 1.2:
                cv2.ellipse(frame, (645, 560), (int(260 * (t - at)) + 30, 60), 0, 0, 360, (230, 220, 200), -1)
            if kind == "shootout" and 0 <= t - at < 1.2 and int(t * 12) % 2:
                cv2.circle(frame, (760, 455), 16, (150, 230, 255), -1)
        return frame

    def stars(self, frame: np.ndarray, count: int, colour: str, t: float) -> None:
        if colour == "blink":  # grey, dark once a second, as in the real game
            if (t % 1.0) > 0.72:
                return
            colour = "grey"
        size = 2 * HALF + 1
        for slot in range(6):
            cx, cy = 1104 + 144.0 - 24 * slot, 8 + 21.3
            x0, y0 = int(math.floor(cx)) - HALF, int(math.floor(cy)) - HALF
            move = np.float32([[1, 0, (cx - math.floor(cx)) * UP], [0, 1, (cy - math.floor(cy)) * UP]])

            def small(mask: np.ndarray, move=move) -> np.ndarray:
                moved = cv2.warpAffine(mask.astype(np.float32), move, (SIZE + 3, SIZE + 3))[: size * UP, : size * UP]
                return cv2.resize(moved, (size, size), interpolation=cv2.INTER_AREA)[..., None]

            area = frame[y0 : y0 + size, x0 : x0 + size].astype(np.float32)
            if slot >= count:
                area = area * (1 - 0.22 * small(self.fill))  # an unlit star is a faint shadow
            else:
                ring = small(self.ring)
                see_through = {"hollow": WHITE, "outline": HOT}
                if colour in see_through:
                    area = area * (1 - 0.8 * (ring - small(self.fill)))
                    area = area * (1 - small(self.line)) + np.array(see_through[colour], np.float32) * small(self.line)
                elif colour == "off":  # a blinking star while it is dark: only its edge can be seen
                    area = (area * (1 - ring) + 24 * ring) * (1 - 0.25 * small(self.fill))
                else:
                    area = area * (1 - ring) + 24 * ring
                    paint = {"white": WHITE, "grey": GREY, "red": RED}[colour]
                    area = area * (1 - small(self.fill)) + np.array(paint, np.float32) * small(self.fill)
            frame[y0 : y0 + size, x0 : x0 + size] = np.clip(area, 0, 255).astype(np.uint8)

    @staticmethod
    def _write(frame: np.ndarray, words: np.ndarray, x: int, y: int, colour: tuple) -> None:
        h, w = words.shape
        area = frame[y : y + h, x : x + w].astype(np.float32)
        dark = cv2.dilate(words, np.ones((3, 3), np.uint8))[..., None]
        area = area * (1 - 0.8 * dark)
        frame[y : y + h, x : x + w] = (
            area * (1 - words[..., None]) + np.array(colour, np.float32) * words[..., None]
        ).astype(np.uint8)

    def frame(self, t: float) -> np.ndarray:
        banner = next(((a, b, w) for a, b, w in self.s.banners if a <= t < b), None)
        if banner:
            a, b, words = banner
            late, busted = t > a + (b - a) * 0.7, words == "busted"
            if late:  # inside a mission a black screen follows
                frame = np.zeros((720, 1280, 3), np.uint8)
            else:
                frame = coloured(self.background(a), "blue" if busted else "red")
            colour = (235, 235, 235) if not late else (230, 190, 130) if busted else (40, 40, 200)
            picture = self.banner[words]
            self._write(frame, picture, 640 - picture.shape[1] // 2, 352 - picture.shape[0] // 2, colour)
            return frame
        frame = self.background(t)
        for a, b, count, colour in self.s.stars:
            if a <= t < b:
                self.stars(frame, count, colour, t)
        for a, b, words in self.s.notes:
            if a <= t < b:
                picture = self.note[words]
                self._write(frame, picture, 1254 - picture.shape[1], 276, (238, 238, 238))
        return frame


# How blue and how red the game makes a picture, for every amount of green. Measured on real footage.
_FILTER = {
    "blue": ([0, 24, 40, 52, 70, 88, 104, 120, 136, 255], [20, 44, 74, 87, 107, 123, 135, 149, 159, 255], [0, 4, 7, 9, 30, 54, 65, 88, 99, 255]),
    "red": ([0, 8, 24, 40, 56, 72, 88, 104, 120, 136, 152, 255], [5, 15, 29, 47, 61, 76, 92, 109, 126, 142, 154, 255], [20, 45, 92, 92, 108, 113, 129, 146, 162, 184, 198, 255]),
}  # fmt: skip


def coloured(frame: np.ndarray, colour: str) -> np.ndarray:
    """The picture as the game shows it behind Busted (blue) or Wasted and Failed (red)."""
    green = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) * 0.8
    at, blue, red = _FILTER[colour]
    return np.stack([np.interp(green, at, blue), green, np.interp(green, at, red)], axis=-1).astype(np.uint8)


def _noise(random, seconds: float, low: float, high: float) -> np.ndarray:
    n = int(seconds * RATE)
    spectrum = np.fft.rfft(random.standard_normal(n))
    hertz = np.fft.rfftfreq(n, 1 / RATE)
    spectrum[(hertz < low) | (hertz > high)] = 0
    sound = np.fft.irfft(spectrum, n)
    return sound / (np.abs(sound).max() + 1e-9)


def soundtrack(script: Script) -> np.ndarray:
    random = np.random.default_rng(script.seed + 100)
    total = int(script.seconds * RATE)
    t = np.arange(total) / RATE
    engine = 0.03 * np.sign(np.sin(2 * np.pi * (62 + 14 * np.sin(t / 3)) * t)) * (0.6 + 0.4 * np.sin(t * 40))
    track = engine + 0.012 * random.standard_normal(total)

    def add(at: float, piece: np.ndarray) -> None:
        i = int(at * RATE)
        piece = piece[: total - i]
        track[i : i + len(piece)] += piece

    for at, kind in script.sounds:
        if kind == "explosion":
            n = int(2.5 * RATE)
            add(at, 0.95 * _noise(random, 2.5, 25, 700) * np.exp(-np.arange(n) / RATE * 1.8))
            add(at, 0.5 * _noise(random, 0.4, 200, 6000) * np.exp(-np.arange(int(0.4 * RATE)) / RATE * 12))
        elif kind == "crash":
            for k, delay in enumerate((0, 0.07, 0.16, 0.3, 0.42)):
                add(
                    at + delay,
                    (0.9 - 0.13 * k)
                    * _noise(random, 0.9, 150, 7800)
                    * np.exp(-np.arange(int(0.9 * RATE)) / RATE * (7 + 3 * k)),
                )
            for tone in (523, 811, 1370, 2210, 3170):
                ring = np.arange(int(0.8 * RATE)) / RATE
                add(at + 0.05, 0.09 * np.sin(2 * np.pi * tone * ring) * np.exp(-ring * 6))
        elif kind == "shootout":
            for k in range(8):
                shot = np.arange(int(0.13 * RATE)) / RATE
                add(at + k * 0.14, 0.85 * _noise(random, 0.13, 100, 7500) * np.exp(-shot * 45))
        elif kind == "splash":
            n = int(1.8 * RATE)
            add(
                at,
                0.7
                * _noise(random, 1.8, 400, 7000)
                * np.minimum(1, np.arange(n) / 600)
                * np.exp(-np.arange(n) / RATE * 2.4),
            )
    return np.clip(track, -1, 1).astype(np.float32)


def make(out: str | Path, script: Script | None = None, quality: list[str] | None = None) -> tuple[Path, Path]:
    """Writes the video and, next to it, the answer key as .labels.json."""
    script, out = script or story(), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    painter = _Painter(script)
    sound = out.with_suffix(".wav")
    with wave.open(str(sound), "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", ""))
        file.writeframes((soundtrack(script) * 32767).astype(np.int16).tobytes())
    encoder = quality or media._encoders()[0]
    process = subprocess.Popen(
        [
            media.ffmpeg(),
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x720",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(sound),
            "-map",
            "0:v",
            "-map",
            "1:a",
            *encoder,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    for n in range(int(script.seconds * FPS)):
        process.stdin.write(painter.frame(n / FPS).tobytes())
    process.stdin.close()
    if process.wait():
        raise media.MediaError("Could not write the test video")
    sound.unlink()
    labels = out.with_suffix(".labels.json")
    labels.write_text(
        json.dumps(
            [{"name": n, "start": a, "end": b} for n, a, b in sorted(script.truth, key=lambda x: x[1])], indent=1
        )
    )
    return out, labels
