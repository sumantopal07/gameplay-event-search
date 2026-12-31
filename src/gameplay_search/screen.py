"""Reads the game's own words and stars off the screen.

There are three places to watch: the stars, the big words in the middle and the small notes on the
right. Each has its own pace. Nothing there: one look a second. Something there, or something that
just changed: five looks a second, going back to the last quiet look so the first moment is not missed.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cv2
import numpy as np
from rapidfuzz import fuzz

from .profile import Profile
from .stars import Layout, StarFinder, StarReader

FAST = 5  # looks per second when something is going on
KEEP_FAST = 3.0  # seconds of fast looks after the last change
GO_BACK = 3.0  # at most this many seconds back to find the first moment of something
HOLE = 1.5  # looks further apart than this have a hole in the recording between them


@dataclass
class Run:
    """The same thing seen in a row: from `start` to `end`, in `looks` looks."""

    kind: str  # stars or word
    value: str  # "2 white", "0", "busted"
    start: float
    end: float
    looks: int


class Watcher:
    """Watches one place on the screen and decides by itself how often to look."""

    def __init__(self, kind: str, read: Callable[[np.ndarray], str], nothing: str):
        self.kind, self.read, self.nothing = kind, read, nothing
        self.seen: list[tuple[float, str]] = []
        self._recent: deque[tuple[float, np.ndarray]] = deque(maxlen=int(GO_BACK * FAST) + 1)
        self._skipped = 0  # frames since the last look
        self._fast_until = float("-inf")
        self._last: str | None = None

    def see(self, t: float, frame: np.ndarray) -> None:
        """Gets every frame, FAST per second, and looks at the ones that matter."""
        self._recent.append((t, frame))
        fast = t < self._fast_until
        self._skipped += 1
        if not fast and self._skipped < FAST and self._last is not None:
            return
        value = self.read(frame)
        if value != self.nothing or value != (self._last or self.nothing):
            if not fast:
                self._go_back()
            self._fast_until = t + KEEP_FAST
        self.seen.append((t, value))
        self._last, self._skipped = value, 0

    def _go_back(self) -> None:
        """Something appeared. Reads the skipped frames, and further back while it was already there."""
        last_look = self.seen[-1][0] if self.seen else float("-inf")
        found, empty = [], 0
        for t, frame in list(self._recent)[-2::-1]:
            value = self.read(frame)
            empty = empty + 1 if value == self.nothing else 0
            if t <= last_look and empty >= 2:
                break
            found.append((t, value))
        if found:
            self.seen = [s for s in self.seen if s[0] < found[-1][0]] + found[::-1]

    def runs(self, own_from: float = 0.0) -> list[Run]:
        """Turns thousands of looks into a short list of "this was there from A to B"."""
        out: list[Run] = []
        for t, value in vote(self.seen) if self.kind == "stars" else fill(self.seen):
            if t < own_from:
                continue
            if out and out[-1].value == value and t - out[-1].end <= HOLE:
                out[-1].end, out[-1].looks = round(t, 3), out[-1].looks + 1
            else:
                out.append(Run(self.kind, value, round(t, 3), round(t, 3), 1))
        return out if self.kind == "stars" else [r for r in out if r.value != self.nothing]


def vote(seen: list[tuple[float, str]], reach: float = 0.45) -> list[tuple[float, str]]:
    """Corrects single misreadings: every fast look takes the value that most of the looks around it have.

    One look in ten may be wrong this way without moving the moment something started. A real change
    stays where it is, because half of its neighbours are on each side.
    """
    out = []
    for i, (t, value) in enumerate(seen):
        around = [value]
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(seen) and abs(seen[j][0] - t) <= reach:
                around.append(seen[j][1])
                j += step
        most, count = Counter(around).most_common(1)[0]
        out.append((t, most if count > len(around) / 2 else value))
    return out


def fill(seen: list[tuple[float, str]], reach: float = 0.65) -> list[tuple[float, str]]:
    """A word that was read just before and just after was there in between too. Words are missed, never made up."""
    out = list(seen)
    for i, (t, value) in enumerate(seen):
        if not value:
            before = next((v for u, v in reversed(seen[max(0, i - 3) : i]) if v and t - u <= reach), None)
            after = next((v for u, v in seen[i + 1 : i + 4] if v and u - t <= reach), "")
            if before == after:
                out[i] = (t, after)
    return out


class TextArea:
    """One place where the game prints its own words, and the words we know."""

    def __init__(self, ocr, area: dict):
        self.ocr, self.box, self.min_height = ocr, area["box"], area["min_height"]
        self.only_on_filtered = area.get("only_on_dark_red_or_blue", False)
        self.words = [(event, clean(w)) for event, ws in area["words"].items() for w in ws]
        self.words += [(f"sign:{event}", clean(w)) for event, ws in area.get("signs", {}).items() for w in ws]

    def read(self, frame: np.ndarray) -> str:
        """The event whose word is on screen, or an empty string."""
        left, top, right, bottom = self.box
        strip = frame[top:bottom, left:right]
        if not self.only_on_filtered:
            return self._find(strip, self.min_height)
        if not filtered(strip):  # these words never come on a normal picture
            return ""
        found = self._find(strip, self.min_height)
        if not found and (letters := white_letters(strip)) is not None:  # a burning wreck behind them hides letters
            found = self._find(letters, self.min_height / 2)
        return found

    def _find(self, strip: np.ndarray, min_height: float) -> str:
        result = self.ocr(strip, use_cls=False)
        for text, box in zip(result.txts or (), result.boxes if result.txts else ()):
            if np.ptp(np.array(box)[:, 1]) >= min_height:
                if event := best_word(clean(text), self.words):
                    return event
        return ""


def filtered(strip: np.ndarray) -> bool:
    """True when the picture is dark, or when the game coloured all of it red (Wasted, Failed) or blue (Busted)."""
    pixels = strip[::8, ::8].reshape(-1, 3).astype(np.int32)
    if np.median(pixels[:, 1]) <= 60:
        return True
    coloured = pixels[(pixels.max(axis=1) >= 24) & (pixels.min(axis=1) < 160)]  # without black and the white letters
    blue, green, red = coloured.T
    all_red, all_blue = (red > 1.15 * green) & (red > 1.05 * blue), (blue > 1.05 * green) & (red < 0.95 * green)
    return len(coloured) > 0 and max(all_red.mean(), all_blue.mean()) > 0.7


def white_letters(strip: np.ndarray) -> np.ndarray | None:
    """Only what is white in a coloured picture, at half the size. None when that is too little to be a big word."""
    lowest = strip.min(axis=2)  # high in all three colours at once = white, whatever burns behind it
    white = lowest > max(100, 0.85 * np.percentile(lowest, 99))
    if white.mean() < 0.025:
        return None
    picture = cv2.resize(np.where(white, 255, 0).astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return cv2.merge([picture] * 3)


def reader():
    """The text recogniser, set up for small strips. About 20 ms per strip."""
    from rapidocr import RapidOCR

    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    return RapidOCR(params={"Global.log_level": "critical", "Det.limit_side_len": 256, "Det.limit_type": "max"})


def clean(text: str) -> str:
    text = text.lower().translate(str.maketrans("0135|", "oiesl"))
    return re.sub(r"[^\w]+", "", text)


def best_word(text: str, words: list[tuple[str, str]]) -> str | None:
    """The event whose word this is. The whole line has to be that word, give or take a letter."""
    if not text:
        return None
    score, event = max((fuzz.ratio(text, word), event) for event, word in words)
    return event if score >= 84 else None


def settle_brightness(runs: list[Run]) -> list[Run]:
    """Decides whether stars that are neither clearly white nor clearly grey are white or grey.

    How bright a recording is depends on the console and its settings. Grey is the safe answer. They are white only
    when the recording has other stars that stay grey for a while and none that are clearly white. A star that is
    in between for a moment and grey right before or after is a grey one that blinks.
    """
    colours = [r.value.partition(" ")[2] for r in runs]
    whites = sum(r.looks for r, colour in zip(runs, colours) if colour == "white")
    steady_grey = any(colour == "grey" and r.looks >= 3 * FAST for r, colour in zip(runs, colours))
    usual = "white" if steady_grey and whites <= FAST else "grey"
    out: list[Run] = []
    for i, r in enumerate(runs):
        beside = [
            n for n in runs[max(0, i - 1) : i] + runs[i + 1 : i + 2] if n.start - r.end <= HOLE >= r.start - n.end
        ]
        blinks = r.looks <= FAST and any(n.value == r.value.replace("between", "grey") for n in beside)
        value = r.value.replace("between", "grey" if blinks else usual)
        if out and out[-1].value == value and r.start - out[-1].end <= HOLE:
            out[-1].end, out[-1].looks = r.end, out[-1].looks + r.looks
        else:
            out.append(Run(r.kind, value, r.start, r.end, r.looks))
    return out


class ScreenReader:
    def __init__(self, profile: Profile):
        self.stars, self.box = StarReader(profile.stars), profile.stars["box"]
        ocr = reader()
        self.areas = [TextArea(ocr, area) for area in profile.text]

        self.layout: Layout | None = None  # set when the stars are not in their usual place

    def read_stars(self, frame: np.ndarray) -> str:
        stars = self.stars.read(self.stars.crop(frame, self.box, self.layout))
        return f"{stars.count} {stars.colour}" if stars.count else "0"

    def watch(self, frames: Iterable[tuple[float, np.ndarray]], own_from: float = 0.0) -> list[Run]:
        """Everything that was on the screen. Frames come in at FAST per second."""
        watchers = [Watcher("stars", self.read_stars, "0")] + [Watcher("word", a.read, "") for a in self.areas]
        self.finder = StarFinder(self.stars, self.box) if self.layout is None else None
        for t, frame in frames:
            for watcher in watchers:
                watcher.see(t, frame)
            if self.finder:
                if watchers[0].seen and watchers[0].seen[-1][1] != "0":
                    self.finder = None  # they are where they should be
                else:
                    self.finder.see(t, frame)
        return sorted(
            (r for w in watchers for r in settle_brightness(w.runs(own_from))), key=lambda r: (r.start, r.kind)
        )


def join(parts: list[list[Run]], closer_than: float = HOLE) -> list[Run]:
    """Puts the readings of a long recording's parts back together as if it was never cut."""
    out: list[Run] = []
    last: dict[tuple[str, str], Run] = {}
    last_stars: Run | None = None
    for run in sorted((r for part in parts for r in part), key=lambda r: (r.start, r.kind)):
        key = (run.kind, run.value)
        before = last.get(key)
        touching = before is not None and run.start - before.end <= closer_than
        if touching and (run.kind != "stars" or before is last_stars):
            before.end, before.looks = max(before.end, run.end), before.looks + run.looks
            continue
        run = Run(run.kind, run.value, run.start, run.end, run.looks)
        out.append(run)
        last[key] = run
        if run.kind == "stars":
            last_stars = run
    return out


class MotionMeter:
    """How much the picture jumps from one frame to the next, and where the camera cuts."""

    def __init__(self):
        self.times: list[float] = []
        self.change: list[float] = []
        self.speed: list[float] = []  # the change measured against the contrast, so night and day compare
        self.cuts: list[float] = []
        self._breaks: list[float] = []  # cuts, with every step of a fade to white or black
        self._small: np.ndarray | None = None
        self._colours: np.ndarray | None = None

    def add(self, t: float, frame: np.ndarray) -> None:
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        colours = cv2.calcHist([small], [0, 1, 2], None, [6, 6, 6], [0, 256] * 3).ravel()
        colours /= colours.sum()
        if self._small is not None:
            change = float(cv2.absdiff(small, self._small).mean())
            overlap = float(np.minimum(colours, self._colours).sum())
            if change > 25 and overlap < 0.45:
                if not self._breaks or t - self._breaks[-1] > 0.5:
                    self.cuts.append(round(t, 3))
                self._breaks.append(t)
            self.times.append(t)
            self.change.append(change)
            self.speed.append(change / (float(small.std()) + 3))
        self._small, self._colours = small, colours

    def stills(self, below: float = 0.12, looks: int = 3) -> list[tuple[float, float]]:
        """Stretches in which nothing moves at all: an open menu, the map, a white screen. Play always moves a little."""
        return self._stretches(np.array(self.change) < below, looks)

    def calm(self, below: float = 0.25, looks: int = 5) -> list[tuple[float, float]]:
        """Stretches of standing and walking. In a moving car the whole picture changes all the time."""
        speed = np.array(self.speed)
        usual = np.array([np.median(speed[max(0, i - 10) : i + 1]) for i in range(len(speed))])  # over two seconds
        return self._stretches(usual < below, looks)

    def _stretches(self, yes: np.ndarray, looks: int) -> list[tuple[float, float]]:
        edges = np.flatnonzero(np.diff(np.concatenate([[False], yes, [False]]).astype(int)))
        return [
            (round(self.times[a], 3), round(self.times[b - 1], 3))
            for a, b in zip(edges[::2], edges[1::2])
            if b - a >= looks
        ]

    def jumps(self, at_least: float = 4.0) -> list[tuple[float, float]]:
        """Moments when the picture changed far more than in the seconds around it."""
        if len(self.change) < 25:
            return []
        change = np.array(self.change)
        half, out = 25, []
        for i, value in enumerate(change):
            around = change[max(0, i - half) : i + half + 1]
            middle = float(np.median(around))
            spread = float(np.median(np.abs(around - middle))) * 1.48 + 1.5
            score = (value - middle) / spread
            if score >= at_least and value == change[max(0, i - 2) : i + 3].max():
                if not any(abs(self.times[i] - b) < 0.3 for b in self._breaks):
                    out.append((round(self.times[i], 3), round(score, 2)))
        return out
