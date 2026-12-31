"""Turns the best moments of a recording into posts for YouTube: a clip, a title, a description and a thumbnail.

The video model writes the words and picks the thumbnail. Without one, simple rules do. Nothing here goes online:
a person reads every post first, and youtube.py uploads only what they approve.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from psycopg.types.json import Jsonb

from . import media
from .config import settings
from .db import save_calls
from .indexer import clock
from .profile import Profile, load
from .vision import Clip, Eyes, VisionError

# How much a stranger enjoys watching it. Small things only count when something bigger is near.
WORTH = {
    "explosion": 5,
    "car_flip": 5,
    "water_landing": 5,
    "shootout": 4,
    "wasted": 4,
    "busted": 4,
    "crash": 3,
    "escaped_police": 3,
    "mission_failed": 2,
    "police_chase": 2,
    "wanted_up": 1,
    "wanted_start": 1,
}
TOGETHER = 15.0  # things closer than this belong to the same story
SHORTEST, LONGEST = 12.0, 58.0  # seconds of one clip
TITLE, DESCRIPTION, TAGS = 100, 4500, 450  # what YouTube allows, with some room


class PostError(ValueError):
    pass


@dataclass
class Pick:
    """A stretch of a recording that may be worth posting."""

    start: float
    end: float
    score: float
    events: list[dict] = field(default_factory=list)


def picks(db, profile: Profile, recording: int, count: int = 5) -> list[Pick]:
    """The stretches in which the most happens, best first. They never overlap."""
    row = db.execute("select seconds from recordings where id = %s", [recording]).fetchone()
    groups: list[list[dict]] = []
    for e in sorted(_events(db, recording), key=lambda e: e["at"]):
        last = groups[-1] if groups else None
        if last and e["at"] - last[-1]["at"] <= TOGETHER and e["at"] - last[0]["at"] <= LONGEST - 14:
            last.append(e)
        else:
            groups.append([e])
    out = []
    for group in groups:
        best: dict[str, float] = {}
        for e in group:
            best[e["name"]] = max(best.get(e["name"], 0), WORTH[e["name"]] * e["confidence"])
        score = sum(best.values()) + 0.5 * (len(group) - len(best))
        if max(WORTH[n] for n in best) < 3:
            continue
        first, last = group[0], group[-1]
        start = max(0.0, first["at"] - profile.events[first["name"]].before)
        end = min(row["seconds"], last["at"] + profile.events[last["name"]].after + 1.5)
        if end - start < SHORTEST:
            start = max(0.0, end - SHORTEST)
        out.append(Pick(round(start, 2), round(min(end, start + LONGEST), 2), round(score, 2), group))
    chosen: list[Pick] = []
    for p in sorted(out, key=lambda p: -p.score):
        if all(p.end <= c.start or p.start >= c.end for c in chosen):
            chosen.append(p)
    return chosen[:count]


def chosen(db, recording: int, start: float, end: float) -> Pick:
    """A stretch that a person chose, with what is known to happen in it."""
    row = db.execute("select seconds from recordings where id = %s", [recording]).fetchone()
    if not row:
        raise PostError("There is no such recording")
    if not 0 <= start < end <= row["seconds"] + 1:
        raise PostError("That is outside the recording")
    if not 3 <= end - start <= 600:
        raise PostError("A clip can be 3 to 600 seconds long")
    events = [e for e in _events(db, recording) if start <= e["at"] <= end]
    score = sum(WORTH[e["name"]] * e["confidence"] for e in events)
    return Pick(round(start, 2), round(min(end, row["seconds"]), 2), round(score, 2), events)


def _events(db, recording: int) -> list[dict]:
    """What is worth telling, each with the moment that tells it. A chase is told by how it ends."""
    found = db.execute(
        "select name, starts, ends, confidence from events where recording_id = %s and name = any(%s) order by starts",
        [recording, list(WORTH)],
    ).fetchall()
    return [{**e, "at": e["ends"] if e["name"] == "police_chase" else e["starts"]} for e in found]


# ---- the thumbnail ------------------------------------------------------------------------------


def good_pictures(path: str, start: float, end: float, wanted: list[float], count: int = 4) -> list[float]:
    """Moments that make a good still picture: sharp, colourful, not too dark, and close to where things happen.

    `wanted` are moments that matter, the most important one first. The first picture is the best one for it.
    """
    looks = []
    for t, frame in media.frames(path, start, end, 5, (480, 270)):
        play = frame[8:-8, 8:-8]
        grey = cv2.cvtColor(play, cv2.COLOR_BGR2GRAY)
        light, sharp = float(grey.mean()), float(cv2.Laplacian(grey, cv2.CV_32F).std())
        colour = float(cv2.cvtColor(play, cv2.COLOR_BGR2HSV)[..., 1].mean())
        dark = min(1.0, light / 55) * (1.0 if light < 200 else 0.2)
        looks.append((t, dark * (min(sharp, 40) / 40 + 0.35 * colour / 255 + 0.35 * min(1.0, float(grey.std()) / 60))))
    if not looks:
        return [round(start, 2)]

    def value(look: tuple[float, float], near: float, reach: float) -> float:
        return look[1] * float(np.exp(-(((look[0] - near) / reach) ** 2)))

    out: list[float] = []
    for near in wanted:
        free = [x for x in looks if all(abs(x[0] - t) >= 1.0 for t in out)]
        if free and len(out) < count and start <= near <= end:
            out.append(max(free, key=lambda x: value(x, near, 0.7))[0])
    while len(out) < count and (free := [x for x in looks if all(abs(x[0] - t) >= 1.5 for t in out)]):
        out.append(max(free, key=lambda x: x[1])[0])
    return [round(t, 2) for t in out]


def picture(path: str, at: float) -> bytes:
    """The thumbnail itself: 1280 by 720, a little brighter and stronger in colour, because it is seen very small.

    The edges are cut off, because the map, the money, the stars, the notes and the subtitles are there.
    """
    raw = np.frombuffer(media.still(path, at, 1920, best=True), np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    high, wide = frame.shape[:2]
    if abs(wide / high - 16 / 9) < 0.03:
        frame = frame[round(0.06 * high) : round(0.82 * high), round(0.11 * wide) : round(0.87 * wide)]
        frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    else:  # another shape than 16:9 gets black bars
        scale = min(1280 / frame.shape[1], 720 / frame.shape[0])
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[:720, :1280]
        frame = np.zeros((720, 1280, 3), np.uint8)
        y, x = (720 - small.shape[0]) // 2, (1280 - small.shape[1]) // 2
        frame[y : y + small.shape[0], x : x + small.shape[1]] = small
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    middle = float(np.median(lab[..., 0]))
    lift = float(np.clip(np.log(0.42) / np.log(max(middle, 8) / 255), 0.62, 1.0))
    lab[..., 0] = 255 * (lab[..., 0] / 255) ** lift
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 1.15
    done = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return cv2.imencode(".jpg", done, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


# ---- the words ------------------------------------------------------------------------------------

DID = {
    "explosion": "blew something up",
    "car_flip": "flipped the car",
    "water_landing": "ended up in the water",
    "shootout": "got into a shootout",
    "wasted": "got wasted",
    "busted": "got busted",
    "crash": "crashed",
    "escaped_police": "lost the cops",
    "mission_failed": "failed the mission",
    "police_chase": "had the cops on me",
    "wanted_up": "made it worse",
    "wanted_start": "got a wanted star",
}


def by_rules(pick: Pick) -> dict:
    """Plain but true words, for when there is no video model."""
    names = list(dict.fromkeys(e["name"] for e in pick.events))
    told = sorted(sorted(names, key=lambda n: -WORTH[n])[:3], key=names.index)
    story = [DID[n] for n in told] or ["had a quiet moment"]
    seconds = round(pick.events[-1]["at"] - pick.events[0]["at"]) if pick.events else 0
    line = f"{', '.join(story[:-1])}, then {story[-1]}" if len(story) > 1 else story[0]
    titles = [f"I {line}"]
    if len(story) > 1 and seconds >= 3:
        titles.append(f"{line[0].upper()}{line[1:]}, all in {seconds} seconds")
    titles.append(f"How I {story[-1]}")
    main = max(pick.events, key=lambda e: WORTH[e["name"]] * e["confidence"], default=None)
    return {
        "titles": titles,
        "description": f"I {line}. Recorded while playing, nothing staged.",
        "tags": [n.replace("_", " ") for n in names],
        "thumbnail": main["at"] + 0.4 if main else (pick.start + pick.end) / 2,
        "fun": min(10, round(pick.score)),
        "written_by": "rules",
    }


def by_model(eyes: Eyes, path: str, pick: Pick, profile: Profile, heard: str = "") -> dict:
    known = "; ".join(f"{profile.events[e['name']].title} at {e['at'] - pick.start:.0f} s" for e in pick.events[:6])
    clip = Clip(path, pick.start, pick.end, tuple(e["at"] for e in pick.events if pick.start <= e["at"] <= pick.end))
    facts = [f"What is known about it: {known}."] if known else []
    if heard:
        facts.append(f'What people in the game say in it: "{heard}"')
    said = eyes.present(clip, " ".join(facts))
    return {
        "titles": said.titles,
        "description": said.description,
        "tags": said.tags,
        "thumbnail": pick.start + min(said.thumbnail, clip.seconds),
        "fun": said.fun,
        "written_by": eyes.model.name,
    }


def tidy_title(text: str, game: str = "GTA 6") -> str:
    """Fit for YouTube: one line, no < or >, not too long, and the game at the end."""
    text = re.sub(r"[<>]", "", " ".join(text.split())).strip(" \"'“”|-")
    if text.isupper() and len(text) > 12:
        text = text.capitalize()
    named = re.search(r"\bgta\b|grand theft auto", text, re.IGNORECASE)
    tail = "" if named else f" | {game}"
    room = TITLE - len(tail)
    if len(text) > room:
        text = text[:room].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return text + tail


def tidy_description(text: str) -> str:
    text = re.sub(r"[<>]", "", text).strip()
    text = re.sub(r"\s*#\w+", "", text)[:DESCRIPTION].strip()
    return f"{text}\n\nPlayed on PS5.\n\n#GTA6 #GTAVI #gaming"


def tidy_tags(tags: list[str]) -> list[str]:
    out: list[str] = []
    for tag in ["GTA 6", "GTA VI", "Grand Theft Auto VI", *tags, "gameplay", "PS5"]:
        tag = re.sub(r"[<>,#\"]", "", str(tag)).strip()[:60]
        used = sum(len(t) + 3 for t in out)
        if tag and tag.lower() not in {t.lower() for t in out} and used + len(tag) + 3 <= TAGS:
            out.append(tag)
    return out


# ---- the post -------------------------------------------------------------------------------------


def draft(db, recording: int, pick: Pick, eyes: Eyes | None = None, profile: Profile | None = None) -> int:
    """Writes one post and saves it as a draft. Doing it again for the same clip replaces the old draft."""
    profile = profile or load()
    path = db.execute("select path from recordings where id = %s", [recording]).fetchone()["path"]
    note = ""
    said = by_rules(pick)
    if eyes:
        calls: list[dict] = []
        eyes.log = lambda **call: calls.append(call)
        try:
            said = by_model(eyes, path, pick, profile, _heard(db, recording, pick))
        except VisionError as bad:
            note = f"The video model could not write this one, so simple rules did. {bad}"
        finally:
            save_calls(db, recording, calls)
    matter = [said["thumbnail"], *(e["at"] + 0.4 for e in sorted(pick.events, key=lambda e: -WORTH[e["name"]]))]
    pictures = good_pictures(path, pick.start, pick.end, matter)
    titles = list(dict.fromkeys(tidy_title(t) for t in said["titles"] if t.strip())) or [tidy_title("A moment")]
    row = db.execute(
        "insert into posts (recording_id, starts, ends, title, description, tags, ideas, thumbnail, pictures, fun, "
        "written_by, note) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
        "on conflict (recording_id, starts, ends) do update set title = excluded.title, "
        "description = excluded.description, tags = excluded.tags, ideas = excluded.ideas, "
        "thumbnail = excluded.thumbnail, pictures = excluded.pictures, fun = excluded.fun, "
        "written_by = excluded.written_by, note = excluded.note, state = 'draft' "
        "where posts.state in ('draft', 'dropped') returning id",
        [
            recording,
            pick.start,
            pick.end,
            titles[0],
            tidy_description(said["description"]),
            Jsonb(tidy_tags(said["tags"])),
            Jsonb(titles),
            pictures[0],
            Jsonb(pictures),
            said["fun"],
            said["written_by"],
            note,
        ],
    ).fetchone()
    if not row:
        raise PostError("That clip is on YouTube already, or on its way there")
    return row["id"]


def _heard(db, recording: int, pick: Pick) -> str:
    """What people say in the clip. A model that sees only pictures would miss half of the story."""
    rows = db.execute(
        "select words from scenes where recording_id = %s and kind = 'speech' and starts >= %s and ends <= %s "
        "order by starts",
        [recording, pick.start - 0.5, pick.end + 0.5],
    ).fetchall()
    return " ".join(r["words"] for r in rows)[:600].replace('"', "'")


def change(
    db,
    post: int,
    title: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
    thumbnail: float | None = None,
    privacy: str | None = None,
) -> dict:
    """What a person changed. Everything is checked here, because YouTube only says "bad request"."""
    row = db.execute(
        "select p.*, r.seconds from posts p join recordings r on r.id = p.recording_id where p.id = %s", [post]
    ).fetchone()
    if not row:
        raise PostError("There is no such post")
    if row["state"] == "uploaded":
        raise PostError("This one is online already. Change it in YouTube Studio.")
    new = dict(title=title, description=description, tags=tags, thumbnail=thumbnail, privacy=privacy)
    new = {name: value for name, value in new.items() if value is not None}
    if "title" in new:
        new["title"] = " ".join(new["title"].split())
        if not new["title"] or len(new["title"]) > TITLE or re.search("[<>]", new["title"]):
            raise PostError(f"A title needs 1 to {TITLE} characters, without < and >")
    if "description" in new:
        new["description"] = new["description"].strip()
        if len(new["description"].encode()) > 5000 or re.search("[<>]", new["description"]):
            raise PostError("A description can have up to 5000 characters, without < and >")
    if "tags" in new:
        tags = [re.sub(r'[<>,#"]', "", t).strip() for t in new["tags"]]
        tags = list(dict.fromkeys(" ".join(t.split()) for t in tags if t))
        if sum(len(t) + 3 for t in tags) > 500:
            raise PostError("The tags are too long together. YouTube takes 500 characters.")
        new["tags"] = Jsonb(tags)
    if new.get("privacy", "private") not in ("private", "unlisted", "public"):
        raise PostError("Who can see it must be private, unlisted or public")
    if not row["starts"] - 0.01 <= new.get("thumbnail", row["thumbnail"]) <= row["ends"] + 0.01:
        raise PostError("The thumbnail must be a moment of this clip")
    if new:
        fields = ", ".join(f"{name} = %s" for name in new)
        db.execute(f"update posts set {fields}, session = '' where id = %s", [*new.values(), post])
    return db.execute("select * from posts where id = %s", [post]).fetchone()


def files(db, post: int) -> tuple[Path, bytes]:
    """The finished clip and its thumbnail."""
    row = db.execute(
        "select p.*, r.path, r.title as recording, r.fingerprint, r.height from posts p "
        "join recordings r on r.id = p.recording_id where p.id = %s",
        [post],
    ).fetchone()
    if not row:
        raise PostError("There is no such post")
    if not Path(row["path"]).is_file():
        raise PostError(f"The recording has moved: {row['path']}. Add it again from its new place.")
    name = f"post-{row['fingerprint'][:8]}-{row['starts']:.2f}-{row['ends']:.2f}.mp4"
    clip = settings().clips / name
    if not clip.exists():
        media.cut(row["path"], row["starts"], row["ends"], clip, height=min(1080, row["height"]))
    return clip, picture(row["path"], row["thumbnail"])


def save(db, post: int, folder: str | Path) -> list[Path]:
    """Clip, thumbnail and text as three files, for uploading by hand."""
    clip, thumbnail = files(db, post)
    row = db.execute("select * from posts where id = %s", [post]).fetchone()
    name = re.sub(r"[^\w]+", "-", row["title"].split(" | ")[0].lower()).strip("-")[:60] or f"post-{post}"
    folder = Path(folder).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    out = [folder / f"{name}{end}" for end in (".mp4", ".jpg", ".txt")]
    shutil.copyfile(clip, out[0])
    out[1].write_bytes(thumbnail)
    out[2].write_text(f"{row['title']}\n\n{row['description']}\n\nTags: {', '.join(row['tags'])}\n", "utf8")
    return out


def suggest(db, recordings: list[int], eyes: Eyes | None = None, count: int = 5, say=print) -> list[int]:
    """Drafts for the best moments of these recordings. What was posted or dropped before is left alone."""
    profile, found = load(), []
    for number in recordings:
        old = db.execute("select starts, ends from posts where recording_id = %s", [number]).fetchall()
        for p in picks(db, profile, number, count + len(old)):
            if not any(p.start < o["ends"] and p.end > o["starts"] for o in old):
                found.append((p.score, number, p))
    found.sort(key=lambda x: -x[0])
    out = []
    for _, number, pick in found[:count]:
        say(f"Writing a post for {clock(pick.start)} to {clock(pick.end)} of recording {number}")
        out.append(draft(db, number, pick, eyes, profile))
    return out
