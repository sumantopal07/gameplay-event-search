"""The web page. Runs on this computer only."""

from __future__ import annotations

import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import db as database
from . import local_model, media, picker, publish, youtube
from .config import settings
from .indexer import Indexer, to_watch
from .profile import load
from .search import Result, Searcher
from .vision import Eyes, VisionError, choose

HERE = Path(__file__).parent / "static"


class Sentence(BaseModel):
    sentence: str


class Which(BaseModel):
    search: int
    rank: int


class Verdict(Which):
    right: bool


class NewLabel(BaseModel):
    name: str
    start: float
    end: float


class NewFile(BaseModel):
    path: str


class Stretch(BaseModel):
    recording: int
    start: float
    end: float


class Post(BaseModel):
    """What the person sees on the page. Exactly this is saved and uploaded."""

    title: str
    description: str
    tags: list[str]
    thumbnail: float
    privacy: Literal["private", "unlisted", "public"]


class ClientFile(BaseModel):
    path: str = ""


class Work:
    """Jobs that take a while. One at a time, in the background."""

    def __init__(self):
        self.lock = threading.Lock()
        self.waiting: list[tuple[str, Callable[[Callable[[str], None]], str | None]]] = []
        self.now: dict | None = None
        self.last_error = ""

    def add(self, name: str, job: Callable[[Callable[[str], None]], str | None]) -> None:
        """`job` gets a function to tell how far it is. What it returns is shown as a problem."""
        with self.lock:
            self.waiting.append((name, job))
            if self.now is None:
                self.now, self.last_error = {"file": name, "step": "Starting"}, ""
                threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            with self.lock:
                if not self.waiting:
                    self.now = None
                    return
                name, job = self.waiting.pop(0)
                self.now = {"file": name, "step": "Starting"}
            try:
                problem = job(lambda text: self.now.update(step=text))
            except Exception as bad:
                if not isinstance(bad, (media.MediaError, VisionError, youtube.YouTubeError, publish.PostError)):
                    traceback.print_exc()
                problem = str(bad) if name in str(bad) else f"{name}: {bad}"
            if problem:  # of several files, every problem stays on the page
                self.last_error = f"{self.last_error} {problem}".strip()


def _index(path: str) -> Callable:
    def job(say: Callable[[str], None]) -> str:
        with database.connect() as db:
            indexer = Indexer(db, say=say, progress=say)
            say("Checking the file")
            return " ".join(indexer.index(indexer.add(path))["problems"])

    return job


def _write_posts(stretch: Stretch | None = None) -> Callable:
    """Posts for the best moments, or for the clip that somebody chose."""

    def job(say: Callable[[str], None]) -> str | None:
        profile, model = load(), choose(settings())
        eyes = Eyes(model, profile) if model else None
        with database.connect() as db:
            if stretch:
                say("Writing a post")
                pick = publish.chosen(db, stretch.recording, stretch.start, stretch.end)
                publish.draft(db, stretch.recording, pick, eyes, profile)
                return None
            numbers = [r["id"] for r in db.execute("select id from recordings").fetchall()]
            if not publish.suggest(db, numbers, eyes, say=say):
                return "There is nothing new that is worth a post. Search for a moment and press “Make a post” there."
        return None

    return job


def _upload(post: int) -> Callable:
    def job(say: Callable[[str], None]) -> None:
        with database.connect() as db:
            say("Cutting the clip")
            clip, picture = publish.files(db, post)
            youtube.upload(db, post, clip, picture, say)

    return job


def _connect(say: Callable[[str], None]) -> None:
    say("Waiting for your yes in the browser")
    youtube.connect(say=lambda _: None)


def create() -> FastAPI:
    app = FastAPI(title="Gameplay search", docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    profile, cutting = load(), threading.Semaphore(2)
    work, online = Work(), Work()  # an upload does not have to wait until an hour of video is read
    seen_by = {"model": None, "trouble": ""}  # the video model, and why there is none

    def find_model() -> None:
        try:
            seen_by.update(model=choose(settings(), quick=True), trouble="")
        except VisionError as bad:
            seen_by.update(model=None, trouble=str(bad))

    find_model()

    def db():
        with database.connect() as connection:
            yield connection

    def from_page(x_gsearch: str | None = Header(None)):
        """Only our own page can send this header, so other websites cannot press our buttons."""
        if x_gsearch is None:
            raise HTTPException(403, "Open the page to do this")

    def searcher(connection) -> Searcher:
        model = seen_by["model"]
        return Searcher(connection, profile, Eyes(model, profile) if model else None)

    def recording(connection, number: int) -> dict:
        row = connection.execute("select * from recordings where id = %s", [number]).fetchone()
        if not row:
            raise HTTPException(404, "There is no such recording")
        return row

    def saved(connection, which: Which) -> tuple[str, dict]:
        row = connection.execute("select sentence, answer from searches where id = %s", [which.search]).fetchone()
        if not row or not 0 <= which.rank < len(row["answer"]["results"]):
            raise HTTPException(404, "There is no such result")
        return row["sentence"], row["answer"]["results"][which.rank]

    @app.get("/", response_class=HTMLResponse)
    def page():
        return (HERE / "index.html").read_text("utf8")

    @app.get("/api/state")
    def state(connection=Depends(db)):
        rows = connection.execute(
            "select r.id, r.title, r.seconds, r.warnings, r.path, "
            "(select count(*) from events e where e.recording_id = r.id) as events, "
            "(select count(*) from labels l where l.recording_id = r.id) as labels, "
            "(select coalesce(sum(usd), 0) from model_calls c where c.recording_id = r.id) as usd "
            "from recordings r order by r.added_at desc"
        ).fetchall()
        model = seen_by["model"]
        unwatched = to_watch(connection, model)
        for r in rows:
            r["missing"] = media.missing(r.pop("path"))
            r["unwatched"] = r["id"] in unwatched
        return {
            "recordings": rows,
            "can_choose": picker.available(),
            "work": work.now,
            "waiting": len(work.waiting),
            "error": work.last_error,
            "online": online.now,
            "online_error": online.last_error,
            "model": model.name if model else None,
            "free": bool(model and model.free),
            "model_trouble": seen_by["trouble"],
            "free_model": settings().ollama_model if settings().video_model in ("auto", "ollama") else "",
            "events": [
                {
                    "name": e.name,
                    "title": e.title,
                    "period": e.period,
                    "source": e.source,
                    "not_readable": e.not_readable,
                }
                for e in profile.events.values()
            ],
        }

    @app.post("/api/search", dependencies=[Depends(from_page)])
    def search(ask: Sentence, connection=Depends(db)):
        """Answers from the saved timeline. The page then asks for /api/check, one result at a time."""
        if not ask.sentence.strip():
            raise HTTPException(400, "Type what happened first")
        found = searcher(connection).find(ask.sentence[:500])
        answer = found.as_dict()
        for result in answer["results"]:
            result["will_check"] = seen_by["model"] is not None and result["state"] != "confirmed"
        for step in answer["plan"]["steps"]:
            step["titles"] = [profile.events[e].title for e in step["events"]]
        return answer

    @app.post("/api/check", dependencies=[Depends(from_page)])
    def check(which: Which, connection=Depends(db)):
        sentence, result = saved(connection, which)
        checked = searcher(connection).check(sentence, Result(**result))
        return {"state": checked.state, "why": checked.why}

    @app.post("/api/verdict", dependencies=[Depends(from_page)])
    def verdict(click: Verdict, connection=Depends(db)):
        sentence, result = saved(connection, click)
        searcher(connection).verdict(sentence, result, click.right)
        return {"saved": True}

    @app.get("/clip/{number}/{start}-{end}.mp4")
    def clip(number: int, start: float, end: float, preview: bool = False, connection=Depends(db)):
        row = recording(connection, number)
        if not 0 <= start < end <= row["seconds"] + 1:
            raise HTTPException(400, "That is outside the recording")
        try:
            with cutting:
                return FileResponse(
                    searcher(connection).clip(number, start, end, preview=preview), media_type="video/mp4"
                )
        except media.MediaError as bad:
            raise HTTPException(500, str(bad)) from None

    @app.get("/still/{number}/{at}.jpg")
    def still(number: int, at: float, connection=Depends(db)):
        """A picture to show while the clip is being cut."""
        try:
            return Response(
                media.still(recording(connection, number)["path"], at),
                media_type="image/jpeg",
                headers={"Cache-Control": "max-age=86400"},
            )
        except media.MediaError as bad:
            raise HTTPException(404, str(bad)) from None

    @app.get("/video/{number}")
    def video(number: int, connection=Depends(db)):
        path = Path(recording(connection, number)["path"])
        if not path.is_file():
            raise HTTPException(404, "The file has moved")
        return FileResponse(path)

    @app.get("/api/recordings/{number}")
    def timeline(number: int, connection=Depends(db)):
        """What the page draws under a result: the stars over time, and the events."""
        row = recording(connection, number)
        stars = connection.execute(
            "select value, starts, ends from observations where recording_id = %s and kind = 'stars' "
            "and value <> '0' order by starts",
            [number],
        ).fetchall()
        events = connection.execute(
            "select id, name, starts, ends, confidence from events where recording_id = %s order by starts", [number]
        ).fetchall()
        return {
            "id": number,
            "title": row["title"],
            "seconds": row["seconds"],
            "gaps": row["gaps"],
            "warnings": row["warnings"],
            "stars": [[s["starts"], s["ends"], int(s["value"].split()[0]), s["value"].split()[1]] for s in stars],
            "events": [{**e, "title": profile.events[e["name"]].title} for e in events],
        }

    @app.get("/api/recordings/{number}/labels")
    def labels(number: int, connection=Depends(db)):
        return connection.execute(
            'select id, name, starts as start, ends as "end", labeller from labels '
            "where recording_id = %s order by starts",
            [number],
        ).fetchall()

    @app.post("/api/recordings/{number}/labels", dependencies=[Depends(from_page)])
    def add_label(number: int, label: NewLabel, connection=Depends(db)):
        row = recording(connection, number)
        if label.name not in profile.events or not 0 <= label.start <= label.end <= row["seconds"] + 1:
            raise HTTPException(400, "That label does not fit this recording")
        return connection.execute(
            "insert into labels (recording_id, name, starts, ends) values (%s, %s, %s, %s) "
            'returning id, name, starts as start, ends as "end", labeller',
            [number, label.name, round(label.start, 2), round(label.end, 2)],
        ).fetchone()

    @app.delete("/api/labels/{label}", dependencies=[Depends(from_page)])
    def remove_label(label: int, connection=Depends(db)):
        connection.execute("delete from labels where id = %s", [label])
        return {"removed": True}

    def read(files: list[Path]) -> dict:
        for file in map(Path.resolve, files):
            work.add(file.name, _index(str(file)))
        return {"started": len(files)}

    @app.post("/api/add", dependencies=[Depends(from_page)])
    def add(new: NewFile):
        if not new.path.strip():
            raise HTTPException(400, "The box is empty. Paste the path of a video or a folder into it first.")
        return read(media.videos(new.path.strip().strip("'\"")))

    @app.post("/api/choose", dependencies=[Depends(from_page)])
    def choose_files():
        """Opens the computer's own window for choosing files. Answers when somebody has chosen."""
        return read(picker.choose())

    @app.post("/api/recordings/{number}/watch", dependencies=[Depends(from_page)])
    def watch(number: int, connection=Depends(db)):
        """Lets the video model look at a recording that was read without it. Nothing else is done again."""
        row = recording(connection, number)
        if seen_by["model"] is None:
            raise HTTPException(400, "Set up the video model first")
        if why := media.missing(row["path"]):
            raise HTTPException(400, why)
        return read([Path(row["path"])])

    @app.post("/api/model", dependencies=[Depends(from_page)])
    def set_up_model():
        """The free one: updates Ollama with Homebrew when it is too old, downloads the model and tries it."""

        def job(say: Callable[[str], None]) -> None:
            try:
                local_model.prepare(say)
            finally:
                find_model()

        work.add("Video model", job)
        return {"started": True}

    @app.delete("/api/recordings/{number}", dependencies=[Depends(from_page)])
    def forget(number: int, connection=Depends(db)):
        """The video file itself stays."""
        title, now = recording(connection, number)["title"], work.now
        if now and Path(now["file"]).stem == title:
            raise HTTPException(400, "This recording is being read right now. Remove it when that is done.")
        connection.execute("delete from recordings where id = %s", [number])
        return {"removed": True}

    # ---- posts for YouTube ------------------------------------------------------------------

    @app.get("/api/posts")
    def posts(connection=Depends(db)):
        rows = connection.execute(
            "select p.*, r.title as recording_title, r.path from posts p join recordings r on r.id = p.recording_id "
            "where p.state <> 'dropped' order by p.state = 'uploaded', p.fun desc, p.id"
        ).fetchall()
        for r in rows:
            r["missing"] = media.missing(r.pop("path"))
            del r["session"]
        return {"posts": rows, "channel": youtube.channel(), "can_connect": youtube.has_client()}

    @app.post("/api/posts/suggest", dependencies=[Depends(from_page)])
    def suggest():
        work.add("Posts", _write_posts())
        return {"started": True}

    @app.post("/api/posts", dependencies=[Depends(from_page)])
    def new_post(stretch: Stretch, connection=Depends(db)):
        publish.chosen(connection, stretch.recording, stretch.start, stretch.end)  # says at once what is wrong
        work.add("Post", _write_posts(stretch))
        return {"started": True}

    @app.put("/api/posts/{number}", dependencies=[Depends(from_page)])
    def save_post(number: int, post: Post, connection=Depends(db)):
        publish.change(connection, number, **post.model_dump())
        return {"saved": True}

    @app.post("/api/posts/{number}/upload", dependencies=[Depends(from_page)])
    def upload_post(number: int, post: Post, connection=Depends(db)):
        """Takes what is on the screen, so nothing else can go online than what the person has seen."""
        channel = youtube.channel()
        if not channel:
            raise HTTPException(400, "Connect your channel first")
        publish.change(connection, number, **post.model_dump())
        online.add(f"To {channel['handle'] or channel['title']}", _upload(number))
        return {"started": True}

    @app.delete("/api/posts/{number}", dependencies=[Depends(from_page)])
    def drop_post(number: int, connection=Depends(db)):
        connection.execute("update posts set state = 'dropped' where id = %s and state = 'draft'", [number])
        return {"dropped": True}

    @app.get("/thumbnail/{number}/{at}.jpg")
    def thumbnail(number: int, at: float, connection=Depends(db)):
        """Exactly the picture that YouTube would get."""
        with cutting:
            picture = publish.picture(recording(connection, number)["path"], at)
        return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    @app.post("/api/youtube/connect", dependencies=[Depends(from_page)])
    def connect_channel(client: ClientFile):
        if client.path.strip():
            path = Path(client.path.strip().strip("'\"")).expanduser()
            if not path.is_file():
                raise HTTPException(400, f"There is no file at {path}")
            youtube.take_client(path)
        if not youtube.has_client():
            raise HTTPException(400, "Give the client file from Google Cloud first")
        online.add("YouTube", _connect)
        return {"started": True}

    @app.delete("/api/youtube", dependencies=[Depends(from_page)])
    def disconnect_channel():
        youtube.disconnect()
        return {"disconnected": True}

    @app.exception_handler(publish.PostError)
    @app.exception_handler(youtube.YouTubeError)
    @app.exception_handler(media.MediaError)
    def explained(_, problem: Exception):
        return JSONResponse({"detail": str(problem)}, 400)

    app.mount("/static", StaticFiles(directory=HERE), name="static")
    return app
