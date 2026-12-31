"""Puts the three sources together: the screen, the sound and the video model."""

from __future__ import annotations

from .profile import Profile
from .rules import Event, Proof
from .windows import Hint

SAME_MOMENT = 2.0  # the same event twice within this many seconds is one event
SIGNAL_REACH = 3.0  # a bang this close to the moment the model named gives the exact time

# How strong a sound has to be before we mention it without anyone having looked at the picture.
SOUND_ALONE = {"shootout": 0.45, "explosion": 0.45, "crash": 0.25, "water_landing": 0.45}


def from_video(window_start: float, answer: dict, hints: list[Hint], profile: Profile) -> list[Event]:
    """The model says what happened. The bang or thud it belongs to says exactly when."""
    seen = [e for e in answer["events"] if e["type"] in profile.events]
    signs = [h for h in hints if h.source != "video"]
    pairs = sorted(
        (h.kind != e["type"], abs(h.at - window_start - e["start"]), i, j)
        for i, e in enumerate(seen)
        for j, h in enumerate(signs)
        if h.kind in (e["type"], "any") and abs(h.at - window_start - e["start"]) <= SIGNAL_REACH
    )
    exact: dict[int, float] = {}
    for _, _, i, j in pairs:  # the closest pairs first, and no two crashes get the same bang
        if i not in exact and not any(abs(signs[j].at - at) < 1 for k, at in exact.items() if _same(seen, i, k)):
            exact[i] = signs[j].at
    out = []
    for i, e in enumerate(seen):
        said = window_start + e["start"]
        at = exact.get(i, said)
        near = sorted(
            (h for h in signs if abs(h.at - at) < 1 and h.kind in (e["type"], "any")), key=lambda h: -h.strength
        )
        end = max(at, window_start + e["end"]) if profile.events[e["type"]].period else at
        heard = any(h.kind == e["type"] for h in near)
        confidence = (0.85 if e["sure"] else 0.5) + (0.1 if heard else 0.0)
        proof = [Proof("video", e.get("seen") or answer["what_happens"], round(said, 2), confidence)]
        proof += [Proof(h.source, h.why, h.at, round(h.strength, 2)) for h in near[:2]]
        out.append(Event(e["type"], round(at, 2), round(end, 2), min(confidence, 0.95), proof))
    return out


def _same(seen: list[dict], i: int, k: int) -> bool:
    return seen[i]["type"] == seen[k]["type"]


def from_sound(hints: list[Hint]) -> list[Event]:
    """Nobody looked at the picture here, so a loud bang or a note is only ever a "possible" event."""
    out = []
    for h in hints:
        if h.source != "video" and h.kind in SOUND_ALONE and h.strength >= SOUND_ALONE[h.kind]:
            out.append(
                Event(
                    h.kind,
                    h.at,
                    h.at,
                    round(min(0.55, 0.25 + h.strength * 0.4), 3),
                    [Proof(h.source, h.why, h.at, round(h.strength, 2))],
                )
            )
    return out


def tidy(events: list[Event], profile: Profile) -> list[Event]:
    """Overlapping windows and different sources report the same thing twice. Keep it once."""
    out: list[Event] = []
    last: dict[str, Event] = {}
    for e in sorted(events, key=lambda e: (e.start, -e.confidence)):
        before = last.get(e.name)
        reach = 6.0 if profile.events[e.name].period else SAME_MOMENT
        if before and e.start - (before.end if profile.events[e.name].period else before.start) <= reach:
            if e.confidence > before.confidence and not profile.events[e.name].period:
                before.start = e.start
            before.end = max(before.end, e.end, before.start)
            before.confidence = max(before.confidence, e.confidence)
            known = {(p.source, p.detail) for p in before.proof}
            before.proof += [p for p in e.proof if (p.source, p.detail) not in known]
            before.data = {**e.data, **before.data}
        else:
            out.append(e)
            last[e.name] = e
    return out
