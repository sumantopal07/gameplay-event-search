"""The right order, the right limits, and saying no."""

import pytest

from gameplay_search import db as database
from gameplay_search.query import Link
from gameplay_search.rules import Event, Proof
from gameplay_search.search import Moment, Searcher, chains


def add(db, title, events, seconds=3600, gaps=()):
    number = db.execute(
        "insert into recordings (fingerprint, path, title, game, seconds, fps, width, height, has_audio, gaps) "
        "values (%s, %s, %s, 'gta6', %s, 60, 1920, 1080, true, %s) returning id",
        [title, f"/nowhere/{title}.mp4", title, seconds, database.Jsonb(list(gaps))],
    ).fetchone()["id"]
    database.save_events(
        db,
        number,
        [
            Event(n, a, b or a, c, [Proof("screen", "seen", a)], d)
            for n, a, b, c, d in ((e + (None, 0.95, {})[len(e) - 2 :]) for e in events)
        ],
    )
    return number


@pytest.fixture
def search(db, profile):
    return Searcher(db, profile)


def found(answer):
    return [(r.title, r.steps[0]["start"], r.steps[-1]["start"]) for r in answer.results]


def test_order_matters(db, search):
    add(db, "one", [("crash", 100), ("escaped_police", 110), ("crash", 118)])
    assert found(search.find("lost the cops, then crashed right after")) == [("one", 110, 118)]
    assert found(search.find("crashed, then lost the cops")) == [("one", 100, 110)]


def test_right_after_is_twenty_seconds_and_then_is_three_minutes(db, search):
    add(db, "one", [("escaped_police", 100), ("crash", 160)])
    late = search.find("lost the cops, then crashed right after")
    assert not late.results and "1 min" not in late.message and "60 s after" in late.message
    assert late.nearest.steps[-1]["start"] == 160
    assert found(search.find("lost the cops, then crashed")) == [("one", 100, 160)]


def test_steps_must_be_in_one_recording(db, search):
    add(db, "one", [("escaped_police", 100)])
    add(db, "two", [("crash", 105)])
    answer = search.find("lost the cops, then crashed")
    assert not answer.results and "never" in answer.message


def test_never_across_a_hole(db, search):
    add(db, "one", [("escaped_police", 100), ("crash", 110)], gaps=[[103, 108]])
    assert not search.find("lost the cops, then crashed").results


def test_the_closest_pair_comes_first(db, search):
    add(db, "slow", [("escaped_police", 100), ("crash", 250)])
    add(db, "fast", [("escaped_police", 100), ("crash", 104)])
    assert [t for t, *_ in found(search.find("lost the cops, then crashed"))] == ["fast", "slow"]


def test_during_and_ended_with(db, search):
    add(db, "one", [("police_chase", 100, 200), ("explosion", 150), ("explosion", 300), ("busted", 204, 208)])
    assert found(search.find("explosion while being chased")) == [("one", 100, 150)]
    assert found(search.find("police chase that ended with me getting busted")) == [("one", 100, 204)]
    assert not search.find("police chase that ended with me getting wasted").results


def clips(answer):
    return [(r.start, r.end) for r in answer.results]


def test_a_crash_in_a_long_chase_shows_the_crash(db, search, profile):
    add(db, "one", [("police_chase", 100, 900), ("crash", 700), ("crash", 850), ("busted", 903, 905), ("wasted", 990)])
    answer = search.find("crashed during a police chase")
    assert clips(answer) == [(692, 703), (842, 853)]
    ((start, end),) = clips(search.find("police chase that ended with me getting busted"))
    assert end == 909 and end - start == 180
    ((start, end),) = clips(search.find("wasted after a police chase"))
    assert start < 900 and end > 990  # how the chase ended, and what came after it
    search.verdict("crashed during a police chase", answer.as_dict()["results"][0], False)
    assert clips(Searcher(db, profile).find("crashed during a police chase")) == [(842, 853)]


def test_what_was_hit_decides_the_order(db, search):
    number = add(db, "one", [("crash", 100, None, 0.85), ("crash", 500, None, 0.85)])
    for at, seen in ((100, "it hits a white van"), (500, "the car hits a boat on a trailer")):
        db.execute(
            "insert into event_evidence (event_id, source, detail, at, score) "
            "select id, 'video', %s, %s, 0.85 from events where recording_id = %s and starts = %s",
            [seen, at, number, at],
        )
    assert [r.steps[0]["start"] for r in search.find("ran into a boat").results] == [500, 100]
    assert [r.steps[0]["start"] for r in search.find("hit a van").results] == [100, 500]


def test_after_a_chase_counts_from_its_end(db, search):
    add(db, "one", [("police_chase", 100, 400), ("mission_failed", 410)])
    assert found(search.find("mission failed right after a car chase")) == [("one", 100, 410)]


def test_three_steps(db, search):
    add(
        db,
        "one",
        [("wanted_start", 10), ("escaped_police", 60), ("wanted_start", 100), ("escaped_police", 160), ("crash", 170)],
    )
    (first, *_) = search.find("got wanted, lost the cops, then crashed right after").results
    assert [s["start"] for s in first.steps] == [100, 160, 170]


def test_star_counts(db, search):
    add(
        db,
        "one",
        [
            ("police_chase", 100, 160, 0.9, {"top": 5, "level": 5}),
            ("police_chase", 500, 560, 0.9, {"top": 2, "level": 2}),
        ],
    )
    assert found(search.find("five star police chase")) == [("one", 100, 100)]
    assert not search.find("four star police chase").results


def test_nothing_is_invented(db, search):
    assert "no recordings" in search.find("got busted").message
    add(db, "one", [("crash", 100)])
    answer = search.find("got busted")
    assert not answer.results and 'There is no "busted"' in answer.message
    assert "guitar" in search.find("passed the mission").message
    assert "not find anything to look for" in search.find("the the").message
    answer = search.find("driving along the beach")
    assert "was not checked" in answer.message and not answer.checked


def test_unsure_events_are_only_possible(db, search):
    add(db, "one", [("crash", 100, None, 0.45), ("crash", 900)])
    assert [(r.state, r.steps[0]["start"]) for r in search.find("crashed").results] == [
        ("match", 900),
        ("possible", 100),
    ]


def test_what_the_screen_proves_is_confirmed(db, search):
    add(db, "one", [("busted", 100)])
    assert search.find("got busted").results[0].state == "confirmed"


def test_a_wrong_click_removes_only_that_clip(db, search, profile):
    add(db, "one", [("crash", 100), ("crash", 500)])
    answer = search.find("crashed")
    search.verdict("crashed", answer.as_dict()["results"][0], False)
    again = Searcher(db, profile)
    assert [r.steps[0]["start"] for r in again.find("crashed").results] == [500]
    again.verdict("crashed", again.find("crashed").as_dict()["results"][0], True)
    assert db.execute("select name, starts from labels").fetchall() == [{"name": "crash", "starts": 500}]


def test_scenes_and_speech_can_be_searched(db, search):
    from gameplay_search.embed import embedder

    number = add(db, "one", [("explosion", 95), ("explosion", 1000)])
    words = [
        (90, 120, "The player drives a red pickup truck along a beach road at sunset."),
        (120, 150, "He walks into a gun shop and looks at pistols."),
        (990, 1020, "A police helicopter hovers over a motel at night."),
    ]
    for (a, b, text), v in zip(words, embedder().embed([w for *_, w in words])):
        db.execute(
            "insert into scenes (recording_id, part, kind, starts, ends, words, vec, embedder) values (%s, 0, 'scene', %s, %s, %s, %s, %s)",
            [number, a, b, text, database.vector(v), embedder().name],
        )
    assert found(search.find("driving by the sea in the evening"))[0] == ("one", 90, 90)
    assert found(search.find("buying a weapon"))[0] == ("one", 120, 120)
    assert found(search.find("explosion near the motel"))[0] == ("one", 1000, 1000)
    assert not search.find("a wedding ceremony").results


def test_a_very_long_chase_is_not_a_very_long_clip(db, search):
    add(db, "one", [("police_chase", 100, 900)])
    (r,) = search.find("police chase").results
    assert r.end - r.start == 180


def test_clips_stay_inside_the_recording(db, search):
    add(db, "one", [("crash", 1), ("crash", 3599)])
    for r in search.find("crashed").results:
        assert 0 <= r.start < r.end <= 3600


def test_many_candidates_stay_fast():
    import time

    first = [Moment(1, t, t, 0.9, True, "a", "a") for t in range(0, 3600, 6)]
    second = [Moment(1, t + 3, t + 3, 0.9, True, "b", "b") for t in range(0, 3600, 6)]
    started = time.monotonic()
    assert chains([first, second, first], [Link(), Link()], {})
    assert time.monotonic() - started < 3


def _words(db, recording: int, kind: str, words: str):
    from gameplay_search.embed import embedder

    db.execute(
        "insert into scenes (recording_id, part, kind, starts, ends, words, vec, embedder) "
        "values (%s, 0, %s, 10, 40, %s, %s, %s)",
        [recording, kind, words, database.vector(embedder().embed([words])[0]), embedder().name],
    )


def test_no_match_is_never_said_about_pictures_that_nobody_saw(db, search):
    """Speech was written down, but no video model has looked: that is not the same as "there is no white boat"."""
    add(db, "one", [("crash", 100)])
    (one,) = [r["id"] for r in db.execute("select id from recordings").fetchall()]
    _words(db, one, "speech", "the briefcase is under the bridge")
    answer = search.find("white boat")
    assert not answer.checked and "was not checked" in answer.message and "No match" not in answer.message
    both = search.find("crashed near a white boat")  # the part that can be checked is still answered
    assert both.results
    spoken = search.find("briefcase under the bridge")
    assert spoken.results and "not in the picture" in " ".join(spoken.notes)


def test_it_says_which_recordings_were_not_looked_at(db, search):
    add(db, "seen", [("crash", 100)])
    add(db, "unseen", [("crash", 100)])
    seen = db.execute("select id from recordings where title = 'seen'").fetchone()["id"]
    _words(db, seen, "scene", "A white boat drives over the sea")
    answer = search.find("white boat")
    assert found(answer) == [("seen", 10, 10)] and "yet: unseen" in " ".join(answer.notes)
    gone = search.find("a purple elephant")
    assert gone.checked and "No match" in gone.message and "yet: unseen" in " ".join(gone.notes)
