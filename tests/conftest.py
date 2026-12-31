"""Shared test tools: a throw-away database, short test recordings and pretend model servers."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

# A short path: Postgres puts a socket in it, and macOS allows only about 100 characters.
_home = tempfile.TemporaryDirectory(prefix="gs", dir="/tmp", ignore_cleanup_errors=True)
_models = Path(os.environ.get("GSEARCH_TEST_MODELS") or Path(__file__).parents[1] / "data" / "models")
for name in ("GEMINI_API_KEY", "DATABASE_URL", "EMBED_MODEL"):
    os.environ[name] = ""
os.environ.update(GSEARCH_HOME=_home.name, VIDEO_MODEL="none")
if _models.is_dir():  # what setup.sh downloaded; without it the tests download it again
    (Path(_home.name) / "models").symlink_to(_models)

from gameplay_search import config, demo  # noqa: E402
from gameplay_search import db as database  # noqa: E402
from gameplay_search.demo import Script  # noqa: E402
from gameplay_search.profile import load  # noqa: E402


@pytest.fixture(scope="session")
def profile():
    return load()


@pytest.fixture
def db():
    with database.connect() as connection:
        connection.execute("truncate recordings, searches, eval_runs, verdicts restart identity cascade")
        yield connection


@pytest.fixture
def settings(monkeypatch):
    """Changes a setting for one test: settings(MAX_USD_PER_HOUR="0.1")."""

    def change(**values: str):
        for key, value in values.items():
            monkeypatch.setenv(key, value)
        config.settings.cache_clear()
        return config.settings()

    yield change
    monkeypatch.undo()
    config.settings.cache_clear()


def short_story() -> Script:
    """Forty seconds: a crime, a chase, an escape, a crash."""
    s = Script(40)
    s.notes = [(3.0, 6.0, "Crime reported")]
    s.stars = [
        (3.2, 6.0, 1, "hollow"),
        (6.0, 8.0, 1, "grey"),
        (8.0, 20.4, 2, "white"),
        (20.4, 25.0, 2, "blink"),
        (25.0, 28.0, 2, "red"),
    ]
    s.sounds = [(31.4, "crash")]
    s.truth = [
        ("crime_reported", 3.0, 6.0),
        ("wanted_start", 3.2, 3.2),
        ("wanted_up", 8.0, 8.0),
        ("police_chase", 8.0, 20.4),
        ("wanted_end", 25.0, 25.0),
        ("escaped_police", 25.0, 25.0),
        ("crash", 31.4, 31.4),
    ]
    return s


@pytest.fixture(scope="session")
def recording(tmp_path_factory) -> Path:
    return demo.make(tmp_path_factory.mktemp("video") / "short.mp4", short_story())[0]


class Server:
    """A pretend web service that remembers what it was asked."""

    def __init__(self, answer):
        self.asked: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.reply(*answer(self.path, None))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.asked.append({"path": self.path, "body": body, "headers": dict(self.headers)})
                self.reply(*answer(self.path, body))

            def reply(self, code, data):
                raw = (data if isinstance(data, str) else json.dumps(data)).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    running: list[Server] = []

    def start(answer) -> Server:
        running.append(Server(answer))
        return running[-1]

    yield start
    for s in running:
        s.http.shutdown()
        s.http.server_close()
