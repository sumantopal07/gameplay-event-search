"""Reads the wanted stars in the top right corner.

A lit star is one flat colour inside a dark outline. That is what makes it readable on any
background: we compare the inside of the star with its outline, not with the scenery behind it.
A hollow star is the opposite: a bright outline with the scenery showing through. When that outline
is red, the star says the same as a red one: nobody is after you, but the area is still hot.

Stars fill from right to left, so slot 0 is the rightmost one.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

UP = 4  # the crop is enlarged this much before measuring
HALF = 13  # half the size of the measured square, in pixels of a 1280x720 frame
SIZE = 2 * HALF * UP + 1
PAD = 60  # room around the enlarged crop, so squares near the edge stay inside


@dataclass(frozen=True)
class Layout:
    """Where the star row is, when a recording does not have it in the usual place."""

    x: float = 0.0  # centre of the rightmost star, in pixels of a 1280x720 frame
    y: float = 0.0
    scale: float = 1.0

    def as_text(self) -> str:
        return f"{self.x:.1f} {self.y:.1f} {self.scale:.3f}"

    @staticmethod
    def from_text(text: str) -> Layout:
        return Layout(*map(float, text.split()))


@dataclass(frozen=True)
class StarReading:
    count: int  # how many stars are lit
    colour: str | None  # white, grey, red, hollow, between (white or grey), or None when no star is lit
    match: float  # how well the weakest counted star fits the shape (0 to 1)


def _star(radius: float, inner: float) -> np.ndarray:
    """A five-pointed star, point up, as a true/false picture."""
    picture = np.zeros((SIZE, SIZE), np.uint8)
    centre = HALF * UP
    points = []
    for i in range(10):
        r = (radius if i % 2 == 0 else radius * inner) * UP
        angle = -np.pi / 2 + i * np.pi / 5
        points.append((centre + r * np.cos(angle), centre + r * np.sin(angle)))
    cv2.fillPoly(picture, [np.round(np.array(points) * 16).astype(np.int32)], 255, shift=4)
    return picture > 0


class _Shape:
    """Pixels that should be bright, pixels that should be dark, and how much each counts."""

    def __init__(self, parts: list[tuple[np.ndarray, float, float]]):
        used = np.zeros((SIZE, SIZE), bool)
        target = np.zeros((SIZE, SIZE), np.float32)
        weight = np.zeros((SIZE, SIZE), np.float32)
        for mask, value, share in parts:
            used |= mask
            target[mask] = value
            weight[mask] = share / mask.sum()
        self.at = np.flatnonzero(used)
        t, w = target.ravel()[self.at], weight.ravel()[self.at]
        w = w / w.sum()
        t = t - (w * t).sum()
        self.weight = w
        self.weighted_target = w * t
        self.target_power = float((w * t * t).sum())

    def match(self, patches: np.ndarray) -> np.ndarray:
        """Weighted correlation for every patch (last axis = pixels)."""
        mean = patches @ self.weight
        product = patches @ self.weighted_target
        power = (patches * patches) @ self.weight - mean * mean
        return product / np.sqrt(np.maximum(power, 0) * self.target_power + 6.0 * self.target_power)


class StarReader:
    WIDE = [(dx / 2, dy / 2) for dy in range(-3, 4) for dx in range(-3, 4)]  # up to 1.5 pixels off, in half pixels
    NEAR = [(dx / 2, dy / 2) for dy in range(-1, 2) for dx in range(-1, 2)]

    def __init__(self, settings: dict):
        s = settings
        self.slots: int = s["slots"]
        self.first: tuple[float, float] = tuple(s["first"])
        self.pitch: float = s["pitch"]
        self.min_match: float = s["min_match"]
        self.min_match_hollow: float = s["min_match_hollow"]
        self.min_match_red: float = s["min_match_red"]
        self.min_match_outline: float = s["min_match_outline"]
        self.grey_to, self.white_from = s["grey_to"], s["white_from"]

        self.fill = _star(7.4, 0.40)
        self.ring = _star(10.0, 0.40) & ~_star(9.0, 0.40)
        self.solid = _Shape([(self.ring, 0.0, 0.5), (self.fill, 1.0, 0.5)])

        # Video stores colour at half the sharpness of light, so this shape keeps clear of the edge.
        self.red = _Shape([(_star(12.0, 0.42) & ~_star(10.5, 0.42), 0.0, 0.5), (_star(6.5, 0.42), 1.0, 0.5)])

        inside, line = _star(4.6, 0.42), _star(8.0, 0.42) & ~_star(5.2, 0.42)
        dark = _star(10.4, 0.42) & ~_star(9.4, 0.42)
        self.hollow = _Shape([(inside, 0.0, 0.25), (dark, 0.0, 0.25), (line, 1.0, 0.5)])

        around = _star(12.0, 0.42) & ~_star(10.5, 0.42)
        self.outline = _Shape([(_star(4.0, 0.42), 0.0, 0.25), (around, 0.0, 0.25), (line, 1.0, 0.5)])

        self.fill_at, self.ring_at = np.flatnonzero(self.fill), np.flatnonzero(self.ring)
        self.line_at = np.flatnonzero(_star(7.6, 0.42) & ~_star(5.6, 0.42))
        self._rows, self._cols = np.divmod(np.arange(SIZE * SIZE), SIZE)

    def _enlarge(self, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """How light and how red every pixel is, in an enlarged picture with some room around it."""
        up = cv2.resize(crop.astype(np.float32), None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
        up = cv2.copyMakeBorder(up, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
        light = up @ np.array([0.114, 0.587, 0.299], np.float32)
        redness = up[..., 2] - (up[..., 0] + up[..., 1]) / 2
        return light.ravel(), redness.ravel(), light.shape[1]

    def _slot(self, picture: tuple, slot: int, shifts: list[tuple[float, float]]) -> dict:
        """Shape match, brightness and colour of one star, at the shift where it fits best."""
        light, redness, width = picture
        corners = [
            (round((self.first[1] + dy + 0.5 - HALF) * UP - 0.5) + PAD) * width
            + round((self.first[0] - self.pitch * slot + dx + 0.5 - HALF) * UP - 0.5)
            + PAD
            for dx, dy in shifts
        ]
        index = np.array(corners)[:, None] + (self._rows * width + self._cols)[None, :]
        solid = self.solid.match(light[index[:, self.solid.at]])
        hollow = self.hollow.match(light[index[:, self.hollow.at]])
        # A dark red star is as dark as its own outline, so it is looked for in "how red is it" instead.
        red = self.red.match(redness[index[:, self.red.at]])
        outline = self.outline.match(redness[index[:, self.outline.at]])
        best, best_red, best_line = int(np.argmax(solid)), int(np.argmax(red)), int(np.argmax(outline))
        fill, in_red, in_line = index[best, self.fill_at], index[best_red, self.fill_at], index[best_line, self.line_at]
        return {
            "solid": float(solid[best]),
            "hollow": float(hollow.max()),
            "red": float(red[best_red]),
            "fill": float(light[fill].mean()),
            "spread": float(light[fill].std()),
            "ring": float(light[index[best, self.ring_at]].mean()),
            "tint": float(redness[fill].mean()),
            "red_fill": float(redness[in_red].mean()),
            "red_light": float(light[in_red].mean()),
            "red_spread": float(redness[in_red].std()),
            "outline": float(outline[best_line]),
            "line_red": float(redness[in_line].mean()),
            "line_light": float(light[in_line].mean()),
            "shifts": {
                "hollow": shifts[int(np.argmax(hollow))],
                "outline": shifts[best_line],
                "red": shifts[best_red],
                "solid": shifts[best],
            },
        }

    def measure(self, crop: np.ndarray, shifts: list[tuple[float, float]] | None = None) -> list[dict]:
        """Every slot. `crop` is the star box in BGR."""
        picture = self._enlarge(crop)
        return [self._slot(picture, slot, shifts or self.WIDE) for slot in range(self.slots)]

    def _kind(self, m: dict) -> tuple[str | None, float]:
        """Which kind of star is in this slot, if any, and how well it fits."""
        if (
            m["red"] >= self.min_match_red
            and m["red_fill"] > 11
            and m["red_fill"] > 0.25 * m["red_light"]  # real red stars have 0.35 or more, all others 0.16 or less
            and m["red_spread"] < 0.7 * m["red_fill"]
        ):
            return "red", m["red"]
        if (
            m["outline"] >= self.min_match_outline
            and m["line_red"] > 20
            and m["line_red"] > 0.3 * m["line_light"]  # real ones have 0.45 or more
        ):
            return "outline", m["outline"]
        if (
            m["solid"] >= max(self.min_match, m["hollow"])
            and m["fill"] - m["ring"] > 0.10 * m["fill"]
            and m["spread"] < 0.30 * m["fill"]
        ):
            see_through = m["spread"] >= 0.20 * m["fill"] or abs(m["tint"]) > 0.13 * m["fill"]
            if m["fill"] > self.grey_to and see_through:
                return "hollow", m["solid"]  # bright, but not one flat white: that is sky showing through
            if m["spread"] < 0.20 * m["fill"] + 2:
                bright = "white" if m["fill"] >= self.white_from else "grey" if m["fill"] <= self.grey_to else "between"
                return bright, m["solid"]
        if m["hollow"] >= self.min_match_hollow:
            return "hollow", m["hollow"]
        return None, 0.0

    def read(self, crop: np.ndarray) -> StarReading:
        """Counts from the right. The first star may be a little off; the others follow it exactly."""
        picture = self._enlarge(crop)
        count, colour, first, match, shifts = 0, None, 0.0, 1.0, self.WIDE
        for slot in range(self.slots):
            m = self._slot(picture, slot, shifts)
            kind, fit = self._kind(m)
            if kind is None:
                break
            light = m[{"red": "red_light", "outline": "line_light"}.get(kind, "fill")]
            if count and not {"hollow", "outline"} & {kind, colour} and abs(light - first) > 16:
                break  # stars in one row are all equally bright
            if count == 0:
                colour, first = kind, light
                x, y = m["shifts"][kind if kind in ("red", "hollow", "outline") else "solid"]
                shifts = [(x + dx, y + dy) for dx, dy in self.NEAR]
            count += 1
            match = min(match, fit)
        return StarReading(count, "red" if colour == "outline" else colour, round(match, 3) if count else 0.0)

    def crop(self, frame: np.ndarray, box: list[int], layout: Layout | None = None) -> np.ndarray:
        """The star box of a 1280x720 frame, brought to the usual size when the layout differs."""
        left, top, right, bottom = box
        if layout is None:
            return frame[top:bottom, left:right]
        move = np.float32(
            [
                [layout.scale, 0, layout.x - self.first[0] * layout.scale],
                [0, layout.scale, layout.y - self.first[1] * layout.scale],
            ]
        )
        return cv2.warpAffine(
            frame,
            move,
            (right - left, bottom - top),
            borderMode=cv2.BORDER_REPLICATE,
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )


class StarFinder:
    """Looks for lit stars in the whole top right corner.

    A game or console setting can move the star row or change its size. Then the usual place stays empty
    and nothing would ever be found, without any error. This finds the row wherever it is.
    """

    AREA = (760, 0, 1280, 200)
    SCALES = (0.75, 0.81, 0.87, 0.93, 1.0, 1.07, 1.15, 1.24, 1.33, 1.43)
    EVERY = 4.0  # seconds between two frames it looks at
    ENOUGH = 4  # frames that have to agree

    def __init__(self, reader: StarReader, box: list[int]):
        self.reader, self.box, self.found, self._next = reader, box, [], 0.0
        shapes = [reader.fill.astype(np.float32), reader.ring.astype(np.float32)]
        self.templates = []
        for scale in self.SCALES:
            size = int((2 * HALF + 1) * scale) | 1
            fill, ring = (cv2.resize(s, (size, size), interpolation=cv2.INTER_AREA) for s in shapes)
            self.templates.append((scale, size // 2, fill, np.clip(fill + ring, 0, 1)))

    def see(self, t: float, frame: np.ndarray) -> None:
        if t < self._next:
            return
        self._next = t + self.EVERY
        left, top, right, bottom = self.AREA
        area = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY).astype(np.float32)
        peaks = []
        for scale, half, fill, mask in self.templates:
            fit = cv2.matchTemplate(area, fill, cv2.TM_CCOEFF_NORMED, mask=mask)
            fit[~np.isfinite(fit) | (fit > 1.01)] = -1
            high = float(fit.max())
            if high >= 0.85:
                ys, xs = np.nonzero(fit >= high - 0.06)
                k = int(np.argmax(xs))  # the rightmost star is the first one
                peaks.append((high, scale, float(xs[k] + half + left), float(ys[k] + half + top)))
        if peaks:
            _, scale, x, y = max(peaks)
            self.found.append((scale, x, y, frame[top:bottom, left:right].copy()))
            del self.found[:-60]

    def place(self) -> Layout | None:
        """The place that enough frames agree on, measured more finely."""
        groups = [
            [g for g in self.found if g[0] == s and abs(g[1] - x) <= 2 and abs(g[2] - y) <= 2]
            for s, x, y, _ in self.found
        ]
        best = max(groups, key=len, default=[])
        if len(best) < self.ENOUGH:
            return None
        scale, x, y = best[0][0], float(np.median([g[1] for g in best])), float(np.median([g[2] for g in best]))
        left, top, right, bottom = self.AREA
        frames = []
        for *_, corner in best[:8]:
            whole = np.zeros((720, 1280, 3), np.uint8)
            whole[top:bottom, left:right] = corner
            frames.append(whole)

        def fits(place: Layout) -> float:
            total = 0.0
            for frame in frames:
                slots = self.reader.measure(self.reader.crop(frame, self.box, place), [(0.0, 0.0)])
                total += sum(m["solid"] for m in slots if m["solid"] > 0.5)
            return total

        place = Layout(x, y, scale)
        for move, percent, reach in ((1.0, 1.0, 5), (0.5, 0.5, 2), (0.25, 0.25, 2)):  # coarse first, then finer
            near = [
                Layout(place.x + dx * move, place.y + dy * move, place.scale * (1 + n * percent / 100))
                for n in range(-reach, reach + 1)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
            ]
            place = max(near, key=fits)
        good = sum(self.reader.read(self.reader.crop(f, self.box, place)).count > 0 for f in frames)
        return place if good >= min(self.ENOUGH, len(frames)) else None
