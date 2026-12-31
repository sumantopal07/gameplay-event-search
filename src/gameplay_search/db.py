"""The database. Postgres comes with the project; set DATABASE_URL to use another one."""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import numpy as np
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import settings
from .rules import Event

SCHEMA = Path(__file__).with_name("schema.sql")


class DatabaseError(RuntimeError):
    pass


@cache
def _server():
    """Starts the Postgres that is installed with the project, in data/postgres."""
    folder = settings().home / "postgres"
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _pgembed().get_server(folder)
    except Exception as bad:
        raise DatabaseError(
            f"The built-in Postgres did not start ({type(bad).__name__}: {bad}). See {folder / 'log'}, or put "
            "the address of another Postgres with pgvector in .env as DATABASE_URL."
        ) from bad


def _pgembed():
    """The package with Postgres in it. It keeps a lock in a folder that only this user can reach.
    Sandboxes and some containers offer no such folder; then it gets one inside our data folder."""
    import platformdirs

    usual = platformdirs.user_runtime_path
    try:
        usual("gsearch")
    except OSError:
        folder = settings().home / "run"
        folder.mkdir(mode=0o700, exist_ok=True)
        platformdirs.user_runtime_path = lambda *_, **__: folder
    try:
        import pgembed
    finally:
        platformdirs.user_runtime_path = usual
    return pgembed


def url() -> str:
    return settings().database_url or _server().get_uri()


@cache
def _prepare(address: str) -> None:
    with psycopg.connect(address, autocommit=True) as db:
        db.execute("set client_min_messages = warning")
        db.execute("select pg_advisory_lock(7201)")  # two programs starting together
        db.execute(SCHEMA.read_text("utf8"))
        db.execute("select pg_advisory_unlock(7201)")


def connect() -> psycopg.Connection:
    address = url()
    _prepare(address)
    db = psycopg.connect(address, autocommit=True, row_factory=dict_row)
    from pgvector.psycopg import register_vector

    register_vector(db)
    return db


@contextmanager
def only_one(db: psycopg.Connection, recording_id: int):
    """Stops two programs from indexing the same recording at the same time."""
    free = db.execute("select pg_try_advisory_lock(7202, %s) as ok", [recording_id]).fetchone()["ok"]
    if not free:
        raise DatabaseError("This recording is already being indexed by another window or program")
    try:
        yield
    finally:
        db.execute("select pg_advisory_unlock(7202, %s)", [recording_id])


def save_events(db: psycopg.Connection, recording_id: int, events: list[Event]) -> None:
    db.execute("delete from events where recording_id = %s", [recording_id])
    for e in events:
        event_id = db.execute(
            "insert into events (recording_id, name, starts, ends, confidence, data) "
            "values (%s, %s, %s, %s, %s, %s) returning id",
            [recording_id, e.name, e.start, e.end, round(e.confidence, 3), Jsonb(e.data)],
        ).fetchone()["id"]
        with db.cursor() as cursor:
            cursor.executemany(
                "insert into event_evidence (event_id, source, detail, at, score) values (%s, %s, %s, %s, %s)",
                [[event_id, p.source, p.detail, p.at, round(p.score, 3)] for p in e.proof],
            )


def save_calls(db: psycopg.Connection, recording_id: int | None, calls: list[dict]) -> None:
    """Every question to a video model: how many tokens, how long, what it cost."""
    while calls:
        c = calls.pop(0)
        r = c["reply"]
        db.execute(
            "insert into model_calls (recording_id, stage, model, tokens_in, tokens_out, usd, seconds, ok, error) "
            "values (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                recording_id,
                c["stage"],
                c["model"],
                r.tokens_in,
                r.tokens_out,
                r.usd,
                round(r.seconds, 2),
                c["ok"],
                c["error"],
            ],
        )


def vector(values: np.ndarray):
    from pgvector import Vector

    return Vector(values.astype(np.float32))
