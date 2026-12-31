"""From a video file to a list of events, in steps that can stop and carry on.

Every step is remembered under (recording, step, part, version). Running it again skips what is
done, repeats what failed, and redoes only the steps whose version changed.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from psycopg.types.json import Jsonb

from . import combine, media, rules, windows
from . import db as database
from .config import settings
from .embed import embedder
from .profile import Profile, load
from .screen import FAST, MotionMeter, Run, ScreenReader, join
from .stars import Layout
from .vision import Clip, CloseLook, Eyes, Refused, VideoModel, VisionError, choose

PART = 3600.0  # recordings longer than this are read in parts
OVERLAP = 30.0  # each part starts this much early, so nothing is lost at the cut
DESCRIBE = 300.0  # seconds of video in one request for descriptions
DESCRIBE_FREE = 60.0  # a model on this computer sees few pictures at a time
MENU = 1.6  # menus and the map thump and click this close to where they open and close


def cut_parts(seconds: float, length: float = PART, overlap: float = OVERLAP) -> list[tuple[float, float, float]]:
    """(start reading, own from, end) for every part. A leftover under a minute joins the part before."""
    edges = [0.0]
    while seconds - edges[-1] > length + 60:
        edges.append(edges[-1] + length)
    return [(max(0.0, a - overlap), a, b) for a, b in zip(edges, edges[1:] + [seconds])]


class Indexer:
    def __init__(
        self,
        db,
        profile: Profile | None = None,
        model: VideoModel | None | str = "auto",
        say: Callable[[str], None] = print,
        progress: Callable[[str], None] = lambda text: None,
    ):
        self.db, self.profile, self.say, self.progress = db, profile or load(), say, progress
        self.model = choose(settings()) if model == "auto" else model
        self.calls: list[dict] = []
        self.eyes = Eyes(self.model, self.profile, lambda **call: self.calls.append(call)) if self.model else None
        self._screen: ScreenReader | None = None
        self._ears = None

    # ---- the steps ---------------------------------------------------------------------------

    def add(self, path: str | Path) -> int:
        """Registers a file. The same file in another folder is recognised."""
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise media.MediaError(f"No such file: {path}")
        mark = media.fingerprint(path)
        known = self.db.execute("select id, path from recordings where fingerprint = %s", [mark]).fetchone()
        if known:
            if known["path"] != str(path):
                self.db.execute("update recordings set path = %s where id = %s", [str(path), known["id"]])
            return known["id"]
        video = media.probe(path)
        notes = []
        if not video.widescreen:
            notes.append(f"The picture is {video.width}x{video.height}, not 16:9, so stars and banners cannot be read.")
        if video.hlg:
            notes.append("This is an HLG recording, not made by a PS5. Star colours may be misread.")
        if video.height < 720:
            notes.append(f"The picture is only {video.height} lines high. Small text may be missed.")
        if not video.has_audio:
            notes.append("There is no sound in this file.")
        with self.db.transaction():
            recording = self.db.execute(
                "insert into recordings (fingerprint, path, title, game, seconds, fps, width, height, has_audio, gaps, warnings) "
                "values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) returning id",
                [
                    mark,
                    str(path),
                    path.stem,
                    self.profile.name,
                    video.seconds,
                    video.fps,
                    video.width,
                    video.height,
                    video.has_audio,
                    Jsonb(video.gaps),
                    Jsonb(notes),
                ],
            ).fetchone()["id"]
            for number, (starts, own, ends) in enumerate(cut_parts(video.seconds)):
                self.db.execute("insert into parts values (%s, %s, %s, %s, %s)", [recording, number, starts, own, ends])
        return recording

    def index(self, recording: int) -> dict:
        row = self.db.execute("select * from recordings where id = %s", [recording]).fetchone()
        if not Path(row["path"]).is_file():
            raise media.MediaError(f"The file has moved: {row['path']}. Add it again from its new place.")
        started = time.monotonic()
        with database.only_one(self.db, recording):
            parts = self.db.execute(
                "select * from parts where recording_id = %s order by number", [recording]
            ).fetchall()
            for part in parts:
                name = f"part {part['number'] + 1} of {len(parts)}" if len(parts) > 1 else "the recording"
                self._step(
                    row,
                    "screen",
                    part["number"],
                    self._screen_version(),
                    lambda part=part: self._read_screen(row, part),
                    f"Reading the screen of {name}",
                )
                if row["has_audio"]:
                    self._step(
                        row,
                        "sound",
                        part["number"],
                        self._sound_version(),
                        lambda part=part: self._listen(row, part),
                        f"Listening to {name}",
                    )
            problems = []
            if self.eyes and settings().describe_scenes:
                problems += self._describe(row)  # first, because it also points at moments worth a close look
            self._plan(row)
            if self.eyes:
                problems += self._look(row)
            events = self._merge(row)
        return {"events": len(events), "seconds": round(time.monotonic() - started, 1), "problems": problems}

    def _step(self, row: dict, stage: str, part: int, version: str, work: Callable[[], None], what: str) -> bool:
        key = [row["id"], stage, part, version]
        old = self.db.execute(
            "select state from jobs where recording_id = %s and stage = %s and part = %s and version = %s", key
        ).fetchone()
        if old and old["state"] == "done":
            return False
        self.say(what)
        self.db.execute(
            "insert into jobs (recording_id, stage, part, version, state) values (%s, %s, %s, %s, 'running') "
            "on conflict (recording_id, stage, part, version) do update "
            "set state = 'running', attempts = jobs.attempts + 1, error = '', updated_at = now()",
            key,
        )
        started = time.monotonic()
        try:
            with self.db.transaction():  # results and the "done" mark are saved together, or not at all
                work()
                self.db.execute(
                    "update jobs set state = 'done', seconds = %s, updated_at = now() "
                    "where recording_id = %s and stage = %s and part = %s and version = %s",
                    [round(time.monotonic() - started, 2), *key],
                )
        except BaseException as bad:
            self.db.execute(
                "update jobs set state = 'failed', error = %s, updated_at = now() "
                "where recording_id = %s and stage = %s and part = %s and version = %s",
                [f"{type(bad).__name__}: {bad}"[:500], *key],
            )
            raise
        return True

    def _version(self, number: int, *about) -> str:
        return f"{number}-{hashlib.sha256(json.dumps(about, sort_keys=True, default=str).encode()).hexdigest()[:8]}"

    def _screen_version(self) -> str:
        return self._version(6, self.profile.stars, self.profile.text)

    def _sound_version(self) -> str:
        return self._version(3, self.profile.sounds)

    def _save(self, row: dict, part: int, kinds: list[str], found: list[tuple]) -> None:
        self.db.execute(
            "delete from observations where recording_id = %s and part = %s and kind = any(%s)",
            [row["id"], part, kinds],
        )
        with self.db.cursor() as cursor:
            cursor.executemany(
                "insert into observations (recording_id, part, kind, value, starts, ends, score, looks) "
                "values (%s, %s, %s, %s, %s, %s, %s, %s)",
                [[row["id"], part, *f] for f in found],
            )

    def _read_screen(self, row: dict, part: dict) -> None:
        self._screen = self._screen or ScreenReader(self.profile)
        motion, holes = MotionMeter(), [tuple(g) for g in row["gaps"]]

        def frames():
            told = part["starts"]
            for t, frame in media.frames(row["path"], part["starts"], part["ends"], FAST):
                if t - told >= 10:
                    told = t
                    self.progress(f"Reading the screen, {_clock(t)} of {_clock(row['seconds'])}")
                if any(a < t < b for a, b in holes):  # ffmpeg repeats the last picture there
                    continue
                motion.add(t, frame)
                yield t, frame

        wide = abs(row["width"] / row["height"] - 16 / 9) < 0.03
        if wide:
            known = self.db.execute("select layout from recordings where id = %s", [row["id"]]).fetchone()["layout"]
            self._screen.layout = Layout.from_text(known) if known else None
            seen = self._screen.watch(frames(), part["own_from"])
            place = self._screen.finder.place() if self._screen.finder else None
            if place:  # nothing in the usual place, but stars somewhere else: read it again
                self.say(
                    "  The stars are not in their usual place in this recording. Reading it again at the right place"
                )
                self.db.execute("update recordings set layout = %s where id = %s", [place.as_text(), row["id"]])
                self._screen.layout, motion = place, MotionMeter()
                seen = self._screen.watch(frames(), part["own_from"])
            found = [
                ("sign" if r.value.startswith("sign:") else r.kind, r.value.removeprefix("sign:"))
                + (r.start, r.end, 1.0, r.looks)
                for r in seen
            ]
        else:
            found = []
            for _ in frames():  # nothing to read in another shape, but the motion still counts
                pass
        found += [("jump", "picture", t, t, score, 1) for t, score in motion.jumps() if t >= part["own_from"]]
        found += [("cut", "camera", t, t, 1.0, 1) for t in motion.cuts if t >= part["own_from"]]
        found += [("still", "picture", a, b, 1.0, 1) for a, b in motion.stills() if b >= part["own_from"]]
        found += [("calm", "picture", a, b, 1.0, 1) for a, b in motion.calm() if b >= part["own_from"]]
        self._save(row, part["number"], ["stars", "word", "sign", "jump", "cut", "still", "calm"], found)

    def _listen(self, row: dict, part: dict) -> None:
        from . import setup, sound

        if self._ears is None:
            folder = setup.models("tagger", "speech", "vad")
            self._ears = (sound.SoundTagger(folder["tagger"]), sound.SpeechReader(folder["vad"], folder["speech"]))
        tagger, speech = self._ears
        audio = media.sound(row["path"], part["starts"], part["ends"])
        wanted = {label: about["from"] for label, about in self.profile.sounds.items()}
        own = part["own_from"]
        loud = sound.loud_moments(audio, part["starts"])
        found = [("loud", "bang", t, t, extra, 1) for t, extra in loud if t >= own]
        found += [("loud", "thud", t, t, extra, 1) for t, extra in sound.thuds(audio, part["starts"]) if t >= own]
        for h in tagger.listen(audio, part["starts"], wanted):
            if h.start >= own:
                found.append(("sound", h.label, sound.sharpen(h.start, h.end, loud), h.end, h.score, 1))
        self._save(row, part["number"], ["loud", "sound"], found)
        said = [s for s in speech.write_down(audio, part["starts"]) if s.start >= own]
        self._save_scenes(row, part["number"], "speech", [(s.start, s.end, s.text) for s in said])

    def _save_scenes(self, row: dict, part: int, kind: str, found: list[tuple[float, float, str]]) -> None:
        self.db.execute(
            "delete from scenes where recording_id = %s and part = %s and kind = %s", [row["id"], part, kind]
        )
        if not found:
            return
        tool = embedder()
        vectors = tool.embed([words for _, _, words in found])
        with self.db.cursor() as cursor:
            cursor.executemany(
                "insert into scenes (recording_id, part, kind, starts, ends, words, vec, embedder) "
                "values (%s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    [row["id"], part, kind, a, b, words, database.vector(v), tool.name]
                    for (a, b, words), v in zip(found, vectors)
                ],
            )

    # ---- which seconds deserve a close look ---------------------------------------------------

    def _seen(self, row: dict, *kinds: str) -> list[dict]:
        return self.db.execute(
            "select * from observations where recording_id = %s and kind = any(%s) order by starts, id",
            [row["id"], list(kinds)],
        ).fetchall()

    def hints(self, row: dict) -> list[windows.Hint]:
        """Everything that says "something happened here", with how much each sign is worth."""

        def stretches(kind: str, before: float = 0.0, after: float = 0.0, values: tuple = ()) -> list[tuple]:
            found = [o for o in self._seen(row, kind) if not values or o["value"] in values]
            return [(o["starts"] - before, o["ends"] + after) for o in found]

        # Menus, the map and the big words have loud sounds of their own.
        game = stretches("still", MENU, MENU) + stretches("word", 0.3, 0.6, rules.ENDINGS)
        calm = stretches("calm", after=0.4)
        seen = self._seen(row, "sound", "loud", "jump", "sign", "pointed")
        bangs = [o for o in seen if o["kind"] == "loud"]
        out = []
        for o in seen:
            kind, value, at, score = o["kind"], o["value"], o["starts"], o["score"]
            if kind in ("sound", "loud", "jump") and any(a <= at <= b for a, b in game):
                continue
            still = 0.5 if any(a <= at <= b for a, b in calm) else 1.0  # nobody crashes while standing or walking
            if kind == "sound" and value in self.profile.sounds:
                event = self.profile.sounds[value]["hint"]
                strength = score * (still if event == "crash" else 1)
                out.append(windows.Hint(at, event, strength, f"{value}: heard at {score:.0%}"))
            elif kind == "loud" and value == "bang":
                strength = min(0.6, score / 30) * still
                out.append(windows.Hint(at, "any", strength, f"Sudden noise: {score:.0f} dB louder"))
            elif kind == "loud":
                strength = min(0.5, score / 33) * still
                out.append(windows.Hint(at, "any", strength, f"Deep thud: {score:.0f} dB louder"))
            elif kind == "jump":  # mostly the player turning the camera: no crash in real play came with one
                out.append(windows.Hint(at, "any", min(0.2, score / 40), "Sudden jump in the picture", "motion"))
            elif kind == "sign":
                before = [b for b in bangs if at - 3 <= b["starts"] <= at + 0.3]
                exact = max(before, key=lambda b: b["score"])["starts"] if before else max(0.0, at - 1)
                out.append(
                    windows.Hint(exact, value, 0.9, f"The game showed a note about it at {_clock(at)}", "screen")
                )
            elif kind == "pointed":
                out.append(windows.Hint(at, value, 0.5, "The quick look saw something", "video"))
        return out

    def _plan(self, row: dict) -> None:
        films = windows.cutscenes([o["starts"] for o in self._seen(row, "cut")])
        chases = [  # white: the police see the player; grey: they are on their way or searching
            (o["starts"], o["ends"]) for o in self._seen(row, "stars") if o["value"].endswith((" white", " grey"))
        ]
        planned = windows.plan(
            self.hints(row), row["seconds"], films=films, gaps=[tuple(g) for g in row["gaps"]], chases=chases
        )
        # Answers that are already paid for stay, as long as their window is still in the plan.
        keep = [(w.start, w.end) for w in planned]
        with self.db.transaction():
            for old in self.db.execute(
                "select id, starts, ends from windows where recording_id = %s", [row["id"]]
            ).fetchall():
                if (old["starts"], old["ends"]) not in keep:
                    self.db.execute("delete from windows where id = %s", [old["id"]])
            for w in planned:
                self.db.execute(
                    "insert into windows (recording_id, starts, ends, strength, hints, chosen) values (%s, %s, %s, %s, %s, %s) "
                    "on conflict (recording_id, starts, ends) do update set strength = excluded.strength, "
                    "hints = excluded.hints, chosen = excluded.chosen",
                    [row["id"], w.start, w.end, w.strength, Jsonb([h.__dict__ for h in w.hints]), w.chosen],
                )

    # ---- the video model ------------------------------------------------------------------------

    def _spent(self, recording: int) -> float:
        return self.db.execute(
            "select coalesce(sum(usd), 0) as usd from model_calls where recording_id = %s", [recording]
        ).fetchone()["usd"]

    def _ask_all(self, row: dict, jobs: list, ask: Callable, save: Callable, what: str) -> list[str]:
        """Asks the model about many clips, a few at a time. One bad answer does not stop the rest."""
        if not jobs:
            return []
        self.say(f"{what} ({len(jobs)} clips, {self.model.name})")
        limit = settings().max_usd_per_hour * max(row["seconds"] / 3600, 0.1)
        problems, failed_in_a_row, at_once = [], 0, 1 if self.model.free else 4
        waiting = list(jobs)
        with ThreadPoolExecutor(at_once) as pool:
            running = {}
            while waiting or running:
                while waiting and len(running) < at_once:
                    if not self.model.free and self._spent(row["id"]) >= limit:
                        problems.append(
                            f"Stopped after ${self._spent(row['id']):.2f}, the limit for this recording. "
                            f"{len(waiting)} clips were not looked at. MAX_USD_PER_HOUR in .env changes it."
                        )
                        waiting.clear()
                        break
                    job = waiting.pop(0)
                    running[pool.submit(ask, job)] = job
                if not running:
                    break
                done = next(as_completed(running))
                job = running.pop(done)
                try:
                    answer = done.result()
                except Refused as no:  # remember it as "nothing seen", so it is not asked and paid again
                    problems.append(str(no))
                    save(job, None)
                except (VisionError, media.MediaError) as bad:
                    failed_in_a_row += 1
                    problems.append(str(bad))
                    if failed_in_a_row >= 3:
                        problems.append(
                            f"Stopped after three failures in a row. {len(waiting)} clips are left; run this again to continue."
                        )
                        waiting.clear()
                else:
                    failed_in_a_row = 0
                    save(job, answer)
                database.save_calls(self.db, row["id"], self.calls)
        database.save_calls(self.db, row["id"], self.calls)
        return list(dict.fromkeys(problems))

    def _look(self, row: dict) -> list[str]:
        version = f"{self.model.name}/{Eyes.LOOK_VERSION}"
        todo = self.db.execute(
            "select * from windows where recording_id = %s and chosen and (answer is null or model <> %s) order by strength desc",
            [row["id"], version],
        ).fetchall()

        def save(w: dict, answer) -> None:
            answer = answer or CloseLook(what_happens="The video model refused to look at this.", events=[])
            self.db.execute(
                "update windows set answer = %s, model = %s where id = %s",
                [Jsonb(answer.model_dump()), version, w["id"]],
            )

        return self._ask_all(
            row,
            todo,
            lambda w: self.eyes.look_closely(
                Clip(
                    Path(row["path"]),
                    w["starts"],
                    w["ends"],
                    tuple(h["at"] for h in w["hints"] if h.get("source") != "video"),  # that one is only roughly right
                )
            ),
            save,
            "Looking closely",
        )

    def _describe(self, row: dict) -> list[str]:
        version = f"{self.model.name}/{Eyes.SCENE_VERSION}/{embedder().name}"
        length = DESCRIBE_FREE if self.model.free else DESCRIBE
        jobs, start, number = [], 0.0, 0
        done = {
            r["part"]
            for r in self.db.execute(
                "select part from jobs where recording_id = %s and stage = 'describe' and version = %s and state = 'done'",
                [row["id"], version],
            ).fetchall()
        }
        while start < row["seconds"] - 1:
            end = min(start + length, row["seconds"])
            if number not in done:
                jobs.append((number, start, end))
            start, number = end, number + 1

        def save(job, answer) -> None:
            def work() -> None:
                scenes, moments = (answer.scenes, answer.moments) if answer else ([], [])
                self._save_scenes(row, job[0], "scene", [(s.start, s.end, s.text) for s in scenes])
                self._save(row, job[0], ["pointed"], [("pointed", m.type, m.time, m.time, 0.5, 1) for m in moments])

            self._step(row, "describe", job[0], version, work, f"  described {_clock(job[1])}")

        return self._ask_all(
            row,
            jobs,
            lambda job: self.eyes.describe(Clip(Path(row["path"]), job[1], job[2])),
            save,
            "Describing scenes",
        )

    # ---- everything together ----------------------------------------------------------------------

    def _merge(self, row: dict) -> list[rules.Event]:
        """Cheap, so it is simply redone every time."""
        gaps = [tuple(g) for g in row["gaps"]]
        by_part: dict[int, list[Run]] = {}
        for o in self._seen(row, "stars", "word"):
            by_part.setdefault(o["part"], []).append(Run(o["kind"], o["value"], o["starts"], o["ends"], o["looks"]))
        events = rules.find_events(join(list(by_part.values())), gaps, self.profile.rules)
        for w in self.db.execute("select * from windows where recording_id = %s", [row["id"]]).fetchall():
            hints = [windows.Hint(**h) for h in w["hints"]]
            events += (
                combine.from_video(w["starts"], w["answer"], hints, self.profile)
                if w["answer"]
                else combine.from_sound(hints)
            )
        events = combine.tidy(events, self.profile)
        with self.db.transaction():
            database.save_events(self.db, row["id"], events)
        return events


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


clock = _clock


def to_watch(db, model: VideoModel | None) -> set[int]:
    """Recordings that this video model has not looked at from beginning to end."""
    if model is None or not settings().describe_scenes:
        return set()
    length = DESCRIBE_FREE if model.free else DESCRIBE
    rows = db.execute(
        "select id from recordings r where seconds > 1 and ceil((seconds - 1) / %s) > "
        "(select count(*) from jobs j where j.recording_id = r.id and j.stage = 'describe' and j.state = 'done' "
        "and starts_with(j.version, %s))",
        [length, f"{model.name}/{Eyes.SCENE_VERSION}/"],
    ).fetchall()
    return {r["id"] for r in rows}
