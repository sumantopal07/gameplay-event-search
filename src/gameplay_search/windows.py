"""Chooses which few seconds are worth a slow, paid look by the video model."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

BEFORE = 4.0  # start this long before the first sign, so the lead-up is visible
AFTER = 6.0  # and keep going this long after the last one
SHORTEST, LONGEST = 10.0, 15.0
SECONDS_PER_HOUR = 900  # at most 15 minutes of close looks for each hour of recording
AT_LEAST = 180.0  # a short recording gets three minutes anyway: it costs a few cents
CHASED = 0.25  # how much it counts that the police are after the player: most crashes and shootouts happen then


@dataclass(frozen=True)
class Hint:
    """A sign that something may have happened: a bang, a thud, a note from the game."""

    at: float
    kind: str  # the event it points to, or "any"
    strength: float  # 0 to 1
    why: str
    source: str = "sound"  # sound, motion, screen or video


@dataclass
class Window:
    start: float
    end: float
    hints: list[Hint] = field(default_factory=list)
    chased: bool = False
    chosen: bool = True

    @property
    def strength(self) -> float:
        """Several weak signs together count for more than one of them alone."""
        miss = 1 - CHASED if self.chased else 1.0
        best: dict[str, float] = {}
        for h in self.hints:  # the same sound ten times is still one sign
            best[h.why.split(":")[0]] = max(best.get(h.why.split(":")[0], 0), h.strength)
        for value in best.values():
            miss *= 1 - min(value, 0.99)
        return round(1 - miss, 4)


def cutscenes(cuts: list[float], within: float = 20.0, many: int = 5) -> list[tuple[float, float]]:
    """Stretches where the camera cuts often. Films do that, playing doesn't."""
    out: list[tuple[float, float]] = []
    for i in range(len(cuts) - many + 1):
        a, b = cuts[i], cuts[i + many - 1]
        if b - a <= within:
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
    return out


def rest(stretches: list[tuple[float, float]], taken: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """What is left of the stretches without the taken parts, in pieces of 3 to 12 seconds."""
    out: list[tuple[float, float]] = []
    for whole in stretches:
        free = [whole]
        for a, b in taken:
            free = [p for x, y in free for p in ((x, min(y, a)), (max(x, b), y)) if p[1] - p[0] >= 3]
        for x, y in free:
            count = math.ceil((y - x) / 12)
            edges = [x + i * (y - x) / count for i in range(count + 1)]
            out += [(round(a - (1 if i else 0), 2), round(b, 2)) for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    return out


def plan(
    hints: list[Hint],
    seconds: float,
    *,
    films: list[tuple[float, float]] = (),
    gaps: list[tuple[float, float]] = (),
    chases: list[tuple[float, float]] = (),
    per_hour: float = SECONDS_PER_HOUR,
) -> list[Window]:
    """Groups hints into windows of 10 to 15 seconds and keeps the strongest that fit the budget.

    What is left of a police chase is planned as well, for when there is budget to spare: sirens and music can hide
    a crash completely.
    """
    windows: list[Window] = []
    for hint in sorted(hints, key=lambda h: h.at):
        if any(a <= hint.at <= b for a, b in films):
            hint = replace(hint, strength=hint.strength * 0.3)
        begin = max(0.0, hint.at - BEFORE)
        last = windows[-1] if windows else None
        gap = last and any(last.end <= a + BEFORE and b <= hint.at + 0.01 and a >= last.start for a, b in gaps)
        if last and not gap and hint.at + min(AFTER, 2.0) <= last.start + LONGEST and begin <= last.end:
            last.hints.append(hint)
            last.end = max(last.end, min(hint.at + AFTER, last.start + LONGEST))
        else:
            if last and not gap:
                begin = max(begin, min(last.end - 1.0, hint.at - 1.0))  # share a second, not the whole lead-up
            windows.append(Window(begin, max(begin + SHORTEST, hint.at + AFTER), [hint]))
    for w in windows:
        w.start, w.end = round(w.start, 2), round(min(w.end, seconds), 2)
        for a, b in gaps:  # never look into or across a hole
            if w.start < b and w.end > a:
                w.start, w.end = (min(w.start, a), a) if w.hints[0].at <= a else (b, max(w.end, b))
    chases = [(max(0.0, a), min(b, seconds)) for a, b in chases]
    windows += [Window(a, b) for a, b in rest(chases, [(w.start, w.end) for w in windows] + list(gaps))]
    for w in windows:
        w.chased = any(w.start < b and w.end > a for a, b in chases)
    budget = max(AT_LEAST, per_hour * seconds / 3600)
    for w in sorted(windows, key=lambda w: -w.strength):
        length = w.end - w.start
        w.chosen = length > 1 and length <= budget
        if w.chosen:
            budget -= length
    return sorted(windows, key=lambda w: w.start)
