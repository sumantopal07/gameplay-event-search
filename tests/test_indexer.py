"""Indexing can stop anywhere and carry on, and never pays for the same answer twice."""

import json

import pytest

from gameplay_search import evaluate, indexer, media
from gameplay_search.demo import Script, make
from gameplay_search.indexer import Indexer
from gameplay_search.vision import Reply, VisionError


class Pretend:
    """A video model that knows the answer key. `fail` makes chosen calls go wrong."""

    free = False

    def __init__(self, truth, fail=lambda n: False, usd=0.001, name="pretend", points=()):
        self.truth, self.fail, self.usd, self.name, self.calls = truth, fail, usd, name, []
        self.points = points  # what it notices in the quick look: (event, time)

    def ask(self, clip, prompt, schema, *, fps=1, detail="low"):
        self.calls.append((clip.start, clip.end))
        if self.fail(len(self.calls)):
            raise VisionError("the line went dead")
        if "scenes" in schema["properties"]:
            scene = {"start": 0, "end": clip.seconds, "text": "The player drives a red car along a street."}
            moments = [{"type": n, "time": t - clip.start} for n, t in self.points if clip.start <= t < clip.end]
            return Reply({"scenes": [scene], "moments": moments}, 100, 10, self.usd)
        events = [
            {
                "type": t["name"],
                "start": t["start"] - clip.start + 0.8,
                "end": t["end"] - clip.start + 1,
                "sure": True,
                "seen": "it happens",
            }
            for t in self.truth
            if clip.start <= t["start"] <= clip.end
            and t["name"] in schema["properties"]["events"]["items"]["properties"]["type"]["enum"]
        ]
        return Reply({"what_happens": "Something.", "events": events}, 100, 10, self.usd)


@pytest.fixture
def truth(recording):
    return json.loads(recording.with_suffix(".labels.json").read_text())


def quiet(_):
    pass


def events(db, number):
    return [
        (r["name"], r["starts"], r["confidence"])
        for r in db.execute("select * from events where recording_id = %s order by starts, name", [number]).fetchall()
    ]


def score(db, profile, number, truth):
    return evaluate.score_events(db, profile, [number], {number: truth}).groups


def test_everything_is_found_and_the_sound_sets_the_time(db, profile, recording, truth):
    model = Pretend(truth)
    ix = Indexer(db, profile, model, quiet)
    number = ix.add(recording)
    ix.index(number)
    groups = score(db, profile, number, truth)
    assert groups["screen"].f1 == 1.0 and groups["video"].f1 == 1.0
    (crash,) = [e for e in events(db, number) if e[0] == "crash"]
    assert crash[1] == pytest.approx(31.4, abs=0.15)  # the model said 0.8 s later
    assert db.execute("select count(*) as n from scenes where kind = 'scene'").fetchone()["n"] >= 1


def test_running_again_does_nothing_new(db, profile, recording, truth):
    model = Pretend(truth)
    ix = Indexer(db, profile, model, quiet)
    number = ix.add(recording)
    ix.index(number)
    before, calls, said = events(db, number), len(model.calls), []
    assert ix.add(recording) == number
    Indexer(db, profile, model, said.append).index(number)
    assert events(db, number) == before and len(model.calls) == calls and said == []


def test_it_says_how_far_it_is(db, profile, recording):
    told = []
    ix = Indexer(db, profile, None, lambda _: None, told.append)
    ix.index(ix.add(recording))
    assert told == [f"Reading the screen, 0:{s} of 0:40" for s in (10, 20, 30)]


def test_it_carries_on_after_a_crash(db, profile, recording, truth, monkeypatch):
    ix = Indexer(db, profile, Pretend(truth), quiet)
    number = ix.add(recording)

    def stop(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(ix, "_listen", stop)
    with pytest.raises(KeyboardInterrupt):
        ix.index(number)
    states = {r["stage"]: r["state"] for r in db.execute("select stage, state from jobs").fetchall()}
    assert states == {"screen": "done", "sound": "failed"}
    said = []
    Indexer(db, profile, Pretend(truth), said.append).index(number)
    assert not any("Reading the screen" in s for s in said)  # that part was done already
    assert score(db, profile, number, truth)["screen"].f1 == 1.0


def test_failed_questions_are_asked_again_next_time(db, profile, recording, truth):
    flaky = Pretend(truth, fail=lambda n: n == 1)
    ix = Indexer(db, profile, flaky, quiet)
    number = ix.add(recording)
    assert "the line went dead" in ix.index(number)["problems"]
    again = Pretend(truth)
    assert Indexer(db, profile, again, quiet).index(number)["problems"] == []
    assert len(again.calls) == 1
    assert score(db, profile, number, truth)["video"].f1 == 1.0


def test_it_gives_up_when_the_model_is_down(db, profile, recording, truth, monkeypatch):
    dead = Pretend(truth, fail=lambda n: True)
    ix = Indexer(db, profile, dead, quiet)
    number = ix.add(recording)
    monkeypatch.setattr(ix, "hints", lambda row: [indexer.windows.Hint(t, "any", 0.9, "x") for t in range(1, 40, 3)])
    assert any("Stopped after three failures" in p for p in ix.index(number)["problems"])
    assert score(db, profile, number, truth)["screen"].f1 == 1.0  # the rest still works


def test_it_stops_at_the_spending_limit(db, profile, recording, truth, settings):
    settings(MAX_USD_PER_HOUR="1.0")  # a tenth of an hour is the least we count: $0.10
    dear = Pretend(truth, usd=0.11)
    ix = Indexer(db, profile, dear, quiet)
    number = ix.add(recording)
    ix.hints = lambda row: [indexer.windows.Hint(t, "any", 0.9, "x") for t in (5, 20, 35)]
    problems = ix.index(number)["problems"]
    spent = db.execute("select sum(usd) as usd from model_calls").fetchone()["usd"]
    assert any("limit for this recording" in p for p in problems) and spent < 0.10 + 4 * 0.11 + 0.001


def test_the_quick_look_points_at_what_nothing_else_noticed(db, profile, recording, truth):
    silent = truth + [{"name": "car_flip", "start": 12.0, "end": 12.0}]
    ix = Indexer(db, profile, None, quiet)
    number = ix.add(recording)
    ix.index(number)
    db.execute("update observations set value = '1 red' where kind = 'stars'")  # no chase, or that is looked at anyway

    def flips(points):
        Indexer(db, profile, Pretend(silent, name=str(points), points=points), quiet).index(number)
        return [e for e in events(db, number) if e[0] == "car_flip"]

    assert flips([]) == []
    ((_, at, confidence),) = flips([("car_flip", 13.0)])
    assert at == pytest.approx(12.8, abs=0.1) and confidence >= 0.8


def see(db, number, *rows):
    for kind, value, starts, ends, score in rows:
        db.execute(
            "insert into observations (recording_id, part, kind, value, starts, ends, score) values (%s, 0, %s, %s, %s, %s, %s)",
            [number, kind, value, starts, ends, score],
        )


def test_what_a_sign_is_worth(db, profile, recording):
    ix = Indexer(db, profile, None, quiet)
    number = ix.add(recording)
    see(
        db,
        number,
        ("still", "picture", 5.0, 8.0, 1),  # the pause menu
        ("loud", "thud", 4.4, 4.4, 20),
        ("loud", "bang", 9.2, 9.2, 20),
        ("calm", "picture", 10.0, 20.0, 1),  # walking
        ("loud", "thud", 15.0, 15.0, 16.5),
        ("sound", "Fusillade", 16.0, 18.0, 0.4),
        ("loud", "thud", 25.0, 25.0, 16.5),
        ("word", "busted", 30.0, 32.0, 1),
        ("loud", "thud", 30.4, 30.4, 20),
        ("sign", "crash", 26.0, 29.0, 1),
        ("pointed", "car_flip", 35.0, 35.0, 0.5),
    )
    found = {(h.at, h.kind): (round(h.strength, 2), h.source) for h in ix.hints({"id": number})}
    assert found == {
        (15.0, "any"): (0.25, "sound"),
        (16.0, "shootout"): (0.4, "sound"),
        (25.0, "any"): (0.5, "sound"),
        (25.0, "crash"): (0.9, "screen"),  # the note comes a second later, the thud says when
        (35.0, "car_flip"): (0.5, "video"),
    }


def test_the_games_own_note_is_a_possible_crash(db, profile, tmp_path):
    script = Script(20, notes=[(12.0, 15.0, "Engine damaged")], sounds=[(11.0, "crash")])
    ix = Indexer(db, profile, None, quiet)
    number = ix.add(make(tmp_path / "note.mp4", script)[0])
    ix.index(number)
    ((name, at, confidence),) = events(db, number)
    assert name == "crash" and at == pytest.approx(11.0, abs=0.4) and confidence < 0.6


def test_a_new_model_looks_again(db, profile, recording, truth):
    ix = Indexer(db, profile, Pretend(truth), quiet)
    number = ix.add(recording)
    ix.index(number)
    other = Pretend(truth, name="other")
    Indexer(db, profile, other, quiet).index(number)
    assert other.calls


def test_reading_in_parts_gives_the_same_events(db, profile, recording, truth, monkeypatch):
    whole = Indexer(db, profile, None, quiet)
    number = whole.add(recording)
    whole.index(number)
    expected = events(db, number)
    db.execute("delete from recordings")
    monkeypatch.setattr(indexer, "cut_parts", lambda s: [(0, 0, 14), (9, 14, 23), (18, 23, s)])
    parts = Indexer(db, profile, None, quiet)
    number = parts.add(recording)
    parts.index(number)
    assert db.execute("select count(*) as n from parts").fetchone()["n"] == 3
    assert [(n, pytest.approx(t, abs=0.01), c) for n, t, c in expected] == events(db, number)


def test_a_moved_file(db, profile, recording, tmp_path):
    ix = Indexer(db, profile, None, quiet)
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(recording.read_bytes())
    number = ix.add(copy)
    copy.unlink()
    with pytest.raises(media.MediaError, match="has moved"):
        ix.index(number)
    assert ix.add(recording) == number  # the same file from its new place


def test_only_one_program_at_a_time(db, profile, recording):
    from gameplay_search import db as database

    ix = Indexer(db, profile, None, quiet)
    number = ix.add(recording)
    with database.connect() as other, database.only_one(other, number):
        with pytest.raises(database.DatabaseError, match="already being indexed"):
            ix.index(number)
