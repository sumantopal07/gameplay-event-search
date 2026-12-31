"""The web page. Runs on this computer only."""

from __future__ import annotations

import threading
import traceback
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import db as database
from . import media
from .config import settings
from .indexer import Indexer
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


class Work:
    """Recordings waiting to be indexed. One at a time, in the background."""

    def __init__(self):
        self.lock = threading.Lock()
        self.waiting: list[str] = []
        self.now: dict | None = None
        self.last_error = ""

    def add(self, path: str) -> None:
        with self.lock:
            self.waiting.append(path)
            if self.now is None:
                self.now = {"file": Path(path).name, "step": "Starting"}
                threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            with self.lock:
                if not self.waiting:
                    self.now = None
                    return
                path = self.waiting.pop(0)
                self.now = {"file": Path(path).name, "step": "Starting"}
            try:
                with database.connect() as db:
                    indexer = Indexer(db, say=lambda text: self.now.update(step=text))
                    done = indexer.index(indexer.add(path))
                    self.last_error = " ".join(done["problems"])
            except Exception as bad:
                traceback.print_exc()
                self.last_error = f"{Path(path).name}: {bad}"


def create() -> FastAPI:
    app = FastAPI(title="Gameplay search", docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    profile, work, cutting = load(), Work(), threading.Semaphore(2)
    try:
        model, trouble = choose(settings(), quick=True), ""
    except VisionError as bad:
        model, trouble = None, str(bad)

    def db():
        with database.connect() as connection:
            yield connection

    def from_page(x_gsearch: str | None = Header(None)):
        """Only our own page can send this header, so other websites cannot press our buttons."""
        if x_gsearch is None:
            raise HTTPException(403, "Open the page to do this")

    def searcher(connection) -> Searcher:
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
        for r in rows:
            r["missing"] = not Path(r.pop("path")).is_file()
        return {
            "recordings": rows,
            "work": work.now,
            "waiting": len(work.waiting),
            "error": work.last_error,
            "model": model.name if model else None,
            "free": bool(model and model.free),
            "model_trouble": trouble,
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
            result["will_check"] = model is not None and result["state"] != "confirmed"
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

    @app.post("/api/add", dependencies=[Depends(from_page)])
    def add(new: NewFile):
        path = Path(new.path.strip().strip("'\"")).expanduser()
        if not path.is_file():
            raise HTTPException(400, f"There is no file at {path}")
        work.add(str(path))
        return {"started": True}

    app.mount("/static", StaticFiles(directory=HERE), name="static")
    return app
