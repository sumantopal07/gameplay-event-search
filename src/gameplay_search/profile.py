"""Loads what the program knows about one game (see profiles/gta6.toml)."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).parent / "profiles"


@dataclass(frozen=True)
class EventType:
    name: str
    title: str
    source: str  # screen, derived or video
    say: tuple[re.Pattern, ...]  # ways people type it
    before: float  # seconds added to the clip in front
    after: float  # and behind
    within: float  # how far off a time may be when we score ourselves
    period: bool = False  # lasts a while (a chase) instead of one moment (a crash)
    means: str = ""  # what the video model is told to look for
    not_readable: str = ""  # why it cannot be found, when it cannot


@dataclass
class Profile:
    name: str
    title: str
    stars: dict
    rules: dict
    text: list[dict]
    sounds: dict[str, dict]
    events: dict[str, EventType] = field(default_factory=dict)

    @property
    def visual(self) -> list[EventType]:
        """Events only a video model can confirm."""
        return [e for e in self.events.values() if e.source == "video"]


def load(name: str = "gta6") -> Profile:
    path = Path(name) if name.endswith(".toml") else HERE / f"{name}.toml"
    raw = tomllib.loads(path.read_text("utf8"))
    events = {}
    for e in raw["events"]:
        events[e["name"]] = EventType(
            name=e["name"],
            title=e["title"],
            source=e["from"],
            say=tuple(re.compile(rf"\b(?:{words})(?!\w)") for words in e["say"]),
            before=e["before"],
            after=e["after"],
            within=e["within"],
            period=e.get("period", False),
            means=e.get("means", ""),
            not_readable=e.get("not_readable", ""),
        )
    return Profile(
        name=raw["name"],
        title=raw["title"],
        stars=raw["stars"],
        rules=raw["rules"],
        text=raw["text"],
        sounds=raw["sounds"],
        events=events,
    )
