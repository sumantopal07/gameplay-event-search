"""Turns what was on screen into events. Plain rules, no AI, so every answer can be explained."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby

from .screen import Run

ENDINGS = ("busted", "wasted", "mission_failed")


@dataclass
class Proof:
    """One reason to believe an event happened."""

    source: str  # screen, sound, motion or video
    detail: str
    at: float
    score: float = 1.0


@dataclass
class Event:
    name: str
    start: float
    end: float
    confidence: float
    proof: list[Proof] = field(default_factory=list)
    data: dict = field(default_factory=dict)

    @property
    def sure(self) -> bool:
        return self.confidence >= 0.6


@dataclass
class _Level:
    """The same number of stars in a row. Red ones are kept apart: they mean the police lost you."""

    count: int
    red: bool
    start: float
    end: float
    looks: int
    first_colour: str
    hollow: int = 0  # looks in which only the outline was lit: the police don't know who it was
    longest: int = 0  # looks without a break


@dataclass
class _Wanted:
    start: float
    level: int
    top: int
    last_seen: float
    gone: float | None = None
    looks: int = 0
    hollow: int = 0

    @property
    def unknown(self) -> bool:
        """Nobody ever knew who it was, so there was nobody to escape from."""
        return self.hollow > 0.8 * self.looks


def find_events(runs: list[Run], gaps: list[tuple[float, float]], rules: dict) -> list[Event]:
    banners = _words(runs, rules)
    stars = _stars([r for r in runs if r.kind == "stars"], banners, gaps, rules)
    chases = _chases([r for r in runs if r.kind == "stars"], rules)
    events = banners + stars + chases
    _reported_without_words(events, runs, rules)
    _add_level(events, stars)
    return sorted(events, key=lambda e: (e.start, e.name))


def _plural(count: int, colour: str | None = None) -> str:
    return f"{count} {colour + ' ' if colour else ''}star{'s' if count != 1 else ''}"


def _words(runs: list[Run], rules: dict) -> list[Event]:
    """Busted, Wasted, Failed, Crime reported: seen in at least three looks."""
    out = []
    words = sorted((r for r in runs if r.kind == "word"), key=lambda r: (r.value, r.start))
    for name, same in groupby(words, key=lambda r: r.value):
        joined: list[Run] = []
        for run in same:
            if joined and run.start - joined[-1].end <= rules["banner_join"]:
                joined[-1].end, joined[-1].looks = run.end, joined[-1].looks + run.looks
            else:
                joined.append(Run(run.kind, run.value, run.start, run.end, run.looks))
        for run in joined:
            if run.looks >= rules["steady"]:
                shown = name.replace("mission_", "").replace("_", " ")
                out.append(
                    Event(
                        name,
                        run.start,
                        run.end,
                        0.97,
                        [Proof("screen", f'"{shown}" was on screen for {run.end - run.start:.1f} s', run.start)],
                    )
                )
    return out


def _levels(runs: list[Run], rules: dict) -> list[_Level]:
    """Joins the looks to stretches with the same stars, and drops what was seen too briefly to be true."""
    steady, blink = rules["steady"], rules["blink"]
    out: list[_Level] = []
    for run in runs:
        number, _, colour = run.value.partition(" ")
        kind, hollow = (int(number), colour == "red"), run.looks if colour == "hollow" else 0
        same = len(out) - 1
        while same >= 0 and run.start - out[same].end <= blink and (out[same].count, out[same].red) != kind:
            same -= 1
        close = same >= 0 and (same == len(out) - 1 or (kind[0] > 0 and run.start - out[same].end <= blink))
        if close and (out[same].count, out[same].red) == kind:  # blinking stars go away and come right back
            before = out[same]
            before.end, before.looks, before.hollow = run.end, before.looks + run.looks, before.hollow + hollow
            before.longest = max(before.longest, run.looks)
            del out[same + 1 :]
        else:
            out.append(_Level(*kind, run.start, run.end, run.looks, colour, hollow, run.looks))
    return [x for x in out if x.longest >= steady or (x.longest >= 2 and x.looks >= 2 * steady)]


def _stars(runs: list[Run], banners: list[Event], gaps: list[tuple[float, float]], rules: dict) -> list[Event]:
    """Follows one wanted level at a time: it starts, it may go up, and it ends in one of four ways.

    cleared    the stars turned red: the police lost you, but still know what you look like
    busted, wasted, mission_failed    that word came up
    vanished   the stars went away and we never saw why
    """
    events: list[Event] = []
    ends: dict[int, Event] = {}  # end of the last wanted level, to correct it if red shows up late
    wanted: _Wanted | None = None
    endings = sorted((b for b in banners if b.name in ENDINGS), key=lambda b: b.start)
    old: _Wanted | None = None  # the wanted level that ended last
    came_back = rules["come_back"]
    levels = _levels(runs, rules)
    stay = [x.start for x in levels if x.red]
    flashes = [
        r
        for r in runs
        if r.value.endswith("red") and r.looks >= 2 and all(abs(r.start - t) > rules["blink"] for t in stay)
    ]  # a single look can be a dark star in front of something red

    def finish(w: _Wanted, at: float, how: str, why: str, confidence: float) -> None:
        about = {"since": w.start, "level": w.level, "top": w.top}
        nonlocal old
        old = w
        ends.clear()
        ends[0] = Event("wanted_end", at, at, confidence, [Proof("screen", why, at, confidence)], {"how": how, **about})
        events.append(ends[0])
        # Losing the police and being caught or killed both clear the stars. Only one is an escape.
        near = rules["end_near_banner"]
        if how in ("cleared", "vanished") and not w.unknown and not any(abs(at - b.start) <= near for b in endings):
            ends[1] = Event(
                "escaped_police",
                at,
                at,
                min(confidence, 0.95),
                [Proof("screen", why + ", and there was no Busted or Wasted", at, confidence)],
                about,
            )
            events.append(ends[1])

    def settle(w: _Wanted, until: float) -> bool:
        """Closes a wanted level when we can already tell how it ended."""
        begin = w.gone if w.gone is not None else w.last_seen
        banner = next((b for b in endings if w.start <= b.start <= min(until, begin + came_back)), None)
        if banner:
            finish(
                w,
                min(begin, banner.start) if w.gone is not None else banner.start,
                banner.name,
                f"the stars went away with {banner.name.replace('_', ' ')}",
                0.97,
            )
            return True
        flash = next((r for r in flashes if w.gone is not None and w.last_seen <= r.start <= w.gone + 1), None)
        if flash:
            finish(w, flash.start, "cleared", "the stars flashed red and disappeared", 0.85)
            return True
        if w.gone is not None and until - w.gone > came_back:
            finish(w, w.gone, "vanished", f"the stars disappeared and did not come back for {came_back:.0f} s", 0.5)
            return True
        return False

    for level in levels:
        if wanted and any(wanted.last_seen <= a and b <= level.start + 0.001 for a, b in gaps):
            wanted = None  # the recording stopped: we cannot know how it ended
        if level.count == 0:
            if wanted:
                if wanted.gone is None:
                    wanted.gone = level.start
                if settle(wanted, level.end):
                    wanted = None
            continue
        if wanted and level.red and wanted.gone is not None and level.start - wanted.gone <= rules["blink"]:
            wanted.gone = None  # they were only blinking when they turned red
        if wanted and settle(wanted, level.start):
            wanted = None
        if level.red:
            why = "the stars turned red, so the police lost you"
            if wanted:
                finish(wanted, level.start, "cleared", why, 0.97)
                wanted = None
            elif ends and ends[0].data["how"] == "vanished" and level.start - ends[0].start < 120:
                for event in ends.values():  # we missed the change itself, but red proves it
                    event.confidence = 0.8
                    event.proof.append(Proof("screen", why, level.start, 0.8))
                ends[0].data["how"] = "cleared"
            continue
        if (
            wanted is None
            and old
            and ends
            and ends[0].data["how"] == "vanished"
            and level.count == old.level >= 2
            and level.start - ends[0].start < rules["pause_max"]
        ):
            for event in ends.values():  # the same stars are back after a long pause or film: it never ended
                events.remove(event)
            ends.clear()
            wanted = old
        elif wanted is None:
            wanted = _Wanted(level.start, level.count, level.count, level.end, None, level.looks, level.hollow)
            before = max((r.end for r in runs if r.end < level.start), default=None)
            if before is None or any(before <= a and b <= level.start + 0.001 for a, b in gaps):
                continue  # the recording starts, or goes on after a hole, with the stars already there
            events.append(
                Event(
                    "wanted_start",
                    level.start,
                    level.start,
                    0.97,
                    [Proof("screen", f"{_plural(level.count, level.first_colour)} appeared", level.start)],
                    {"level": level.count, "top": level.count},
                )
            )
        elif level.count > wanted.level:
            events.append(
                Event(
                    "wanted_up",
                    level.start,
                    level.start,
                    0.97,
                    [Proof("screen", f"{_plural(wanted.level)} became {level.count}", level.start)],
                    {"from": wanted.level, "level": level.count, "top": max(wanted.top, level.count)},
                )
            )
            wanted.level = level.count
        elif level.count < wanted.level and level.end - level.start >= 5:
            wanted.level = level.count  # a real drop; a short one is a star we failed to read
        wanted.top = max(wanted.top, level.count)
        wanted.gone, wanted.last_seen = None, level.end
        wanted.looks, wanted.hollow = wanted.looks + level.looks, wanted.hollow + level.hollow
    if wanted:
        settle(wanted, wanted.last_seen + 0.001 if wanted.gone is None else wanted.gone)
    return events


def _chases(runs: list[Run], rules: dict) -> list[Event]:
    """Solid white stars mean the police see you and are after you."""
    spans: list[list] = []
    for run in runs:
        count, _, colour = run.value.partition(" ")
        if colour != "white" or run.looks < rules["steady"]:
            continue
        if spans and run.start - spans[-1][1] <= rules["chase_join"]:
            spans[-1][1], spans[-1][2] = run.end, max(spans[-1][2], int(count))
            spans[-1][3] += run.end - run.start
        else:
            spans.append([run.start, run.end, int(count), run.end - run.start])
    return [
        Event(
            "police_chase",
            a,
            b,
            0.9,
            [Proof("screen", f"white stars for {b - a:.0f} s, up to {_plural(top)}", a)],
            {"level": top, "top": top},
        )
        for a, b, top, white in spans
        if b - a >= rules["chase_min"] and white >= (b - a) / 2  # not just a star that blinks
    ]


def _reported_without_words(events: list[Event], runs: list[Run], rules: dict) -> None:
    """A hollow star means a crime was reported and the police don't know by whom."""
    told = [e.start for e in events if e.name == "crime_reported"]
    starts = [e for e in events if e.name == "wanted_start"]
    for start in starts:
        first = [r for r in runs if r.kind == "stars" and r.value != "0" and 0 <= r.start - start.start <= 2]
        if sum(r.looks if r.value.endswith("hollow") else -r.looks for r in first) <= 0:
            continue
        near = next((e for e in events if e.name == "crime_reported" and abs(e.start - start.start) <= 5), None)
        proof = Proof("screen", "a hollow star appeared", start.start, 0.8)
        if near:
            near.proof.append(proof)
        elif not any(abs(t - start.start) <= 5 for t in told):
            events.append(Event("crime_reported", start.start, start.start, 0.75, [proof]))


def _add_level(events: list[Event], stars: list[Event]) -> None:
    """Remembers how many stars there were when you were busted, wasted or failed."""
    for event in events:
        if event.name not in ENDINGS:
            continue
        ended = next(
            (
                s
                for s in stars
                if s.name == "wanted_end" and s.data["how"] == event.name and s.start <= event.start <= s.start + 30
            ),
            None,
        )
        if ended:
            event.data.update(level=ended.data["level"], top=ended.data["top"], since=ended.data["since"])
