"""From events to a post: which moments, which words, which picture. Nothing here goes online."""

import json

import cv2
import numpy as np
import pytest

from gameplay_search import publish
from gameplay_search.vision import Eyes, Gemini
from tests.test_search import add
from tests.test_vision import gemini

SAID = {
    "what_happens": "A car loses the police and hits a wall.",
    "titles": ["Lost the cops, forgot the wall", "I was free for six seconds", "Lost the cops, forgot the wall"],
    "description": "I finally lost them. Then the wall found me. #wow",
    "tags": ["police escape", "car crash", "GTA 6"],
    "thumbnail": 6.0,
    "fun": 8,
}


def test_the_best_moments_come_first_and_never_overlap(db, profile):
    add(db, "one", [("crash", 100), ("explosion", 106), ("wanted_start", 300), ("crash", 500), ("wasted", 900)])
    found = publish.picks(db, profile, 1)
    assert [round(p.events[0]["at"]) for p in found] == [100, 900, 500]  # a single star is not worth a post
    assert len(found[0].events) == 2 and found[0].start < 100 < 106 < found[0].end
    assert all(p.end - p.start <= publish.LONGEST for p in found)
    ordered = sorted(found, key=lambda p: p.start)
    assert all(a.end <= b.start for a, b in zip(ordered, ordered[1:]))


def test_a_long_shootout_still_makes_a_short_clip(db, profile):
    add(db, "one", [("explosion", 100 + 12 * i) for i in range(20)])
    assert all(publish.SHORTEST <= p.end - p.start <= publish.LONGEST for p in publish.picks(db, profile, 1))


def test_a_clip_that_a_person_chose(db, profile):
    add(db, "one", [("crash", 100), ("wasted", 130), ("busted", 400)])
    pick = publish.chosen(db, 1, 90, 140)
    assert (pick.start, pick.end) == (90, 140) and [e["name"] for e in pick.events] == ["crash", "wasted"]
    with pytest.raises(publish.PostError, match="seconds"):
        publish.chosen(db, 1, 100, 101)
    with pytest.raises(publish.PostError, match="outside"):
        publish.chosen(db, 1, 990, 5000)


@pytest.mark.parametrize(
    ("said", "wanted"),
    [
        ('  "Lost the <cops>"  ', "Lost the cops | GTA 6"),
        ("GTA 6 chase gone wrong", "GTA 6 chase gone wrong"),
        ("I CAN NOT BELIEVE THIS", "I can not believe this | GTA 6"),
        ("one two " * 30, None),
    ],
)
def test_titles_fit_youtube(said, wanted):
    title = publish.tidy_title(said)
    assert len(title) <= 100 and "<" not in title and (wanted is None or title == wanted)


def test_descriptions_and_tags_fit_youtube():
    text = publish.tidy_description("I <b>won</b>. #fyp #viral " + "x" * 9000)
    assert len(text) < 5000 and "<" not in text and "#fyp" not in text and text.endswith("#GTA6 #GTAVI #gaming")
    tags = publish.tidy_tags(["gta 6", "Car, crash", "", "#chase", *(f"tag number {i}" for i in range(80))])
    assert (
        tags[0] == "GTA 6" and "Car crash" in tags and "chase" in tags and len(tags) == len({t.lower() for t in tags})
    )
    assert sum(len(t) + 3 for t in tags) <= publish.TAGS


def test_the_thumbnail_is_a_good_picture_close_to_the_moment(recording):
    times = publish.good_pictures(str(recording), 24, 38, [31.4])
    assert len(times) == 4 and abs(times[0] - 31.4) < 1.5 and min(np.diff(sorted(times))) >= 1
    picture = publish.picture(str(recording), times[0])
    frame = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
    assert picture[:2] == b"\xff\xd8" and frame.shape == (720, 1280, 3) and len(picture) < 2_000_000


def test_without_a_model_the_words_are_plain_but_true(db, profile, recording):
    number = _recorded(db, profile, recording)
    post = _post(db, publish.draft(db, number, publish.chosen(db, number, 18, 37)))
    assert (
        "lost the cops, then crashed" in post["title"] and post["written_by"] == "rules" and len(post["title"]) <= 100
    )
    assert post["privacy"] == "private" and post["state"] == "draft" and len(post["pictures"]) == 4


def test_the_video_model_writes_the_post(db, profile, recording, server):
    number = _recorded(db, profile, recording)
    s = server(gemini([SAID]))
    eyes = Eyes(Gemini("k", "gemini-3.5-flash-lite", s.url), profile)
    post = _post(db, publish.draft(db, number, publish.chosen(db, number, 18, 37), eyes))
    assert post["ideas"] == ["Lost the cops, forgot the wall | GTA 6", "I was free for six seconds | GTA 6"]
    assert post["title"] == post["ideas"][0] and "#wow" not in post["description"]
    assert "car crash" in post["tags"] and post["tags"].count("GTA 6") == 1
    assert abs(post["thumbnail"] - 24) < 1.5 and post["fun"] == 8  # second 6 of a clip that starts at 18
    asked = json.dumps(s.asked[0]["body"])
    assert "Escaped the police at 7 s" in asked  # what we already know helps the model
    assert db.execute("select stage, ok from model_calls").fetchall() == [{"stage": "present", "ok": True}]


def test_a_model_that_fails_does_not_stop_the_post(db, profile, recording, server):
    number = _recorded(db, profile, recording)
    s = server(gemini([400]))
    post = _post(
        db, publish.draft(db, number, publish.chosen(db, number, 18, 37), Eyes(Gemini("k", "m", s.url), profile))
    )
    assert post["written_by"] == "rules" and "could not write" in post["note"]


def test_posted_and_dropped_clips_are_not_suggested_again(db, profile, recording):
    number = _recorded(db, profile, recording)
    (first,) = publish.suggest(db, [number], say=lambda _: None)
    assert publish.suggest(db, [number], say=lambda _: None) == []
    db.execute("update posts set state = 'dropped'")
    assert publish.suggest(db, [number], say=lambda _: None) == []
    post = _post(db, first)
    again = publish.draft(db, number, publish.chosen(db, number, post["starts"], post["ends"]))
    assert again == first and _post(db, first)["state"] == "draft"  # a person may change their mind
    db.execute("update posts set state = 'uploaded'")
    with pytest.raises(publish.PostError, match="already"):
        publish.draft(db, number, publish.chosen(db, number, post["starts"], post["ends"]))


def test_changing_a_post(db, profile, recording):
    number = _recorded(db, profile, recording)
    post = publish.draft(db, number, publish.chosen(db, number, 18, 37))
    db.execute("update posts set session = '5 http://old'")
    changed = publish.change(db, post, title=" My title ", tags=["a, b", "a b"], privacy="public", thumbnail=20.0)
    assert (changed["title"], changed["tags"], changed["privacy"]) == ("My title", ["a b"], "public")
    assert changed["thumbnail"] == 20.0 and changed["session"] == ""  # an upload that was cut off starts anew
    for wrong in ({"title": " "}, {"title": "x" * 101}, {"title": "a < b"}, {"privacy": "all"}, {"thumbnail": 99.0}):
        with pytest.raises(publish.PostError):
            publish.change(db, post, **wrong)
    with pytest.raises(publish.PostError, match="no such post"):
        publish.change(db, 999, title="x")


def test_saving_a_post_for_uploading_by_hand(db, profile, recording, tmp_path, capsys):
    from gameplay_search.cli import main

    number = _recorded(db, profile, recording)
    assert main(["post", "make", str(number), "0:18", "37"]) == 0
    assert main(["post", "save", "1", "--to", str(tmp_path / "out")]) == 0
    clip, picture, text = sorted((tmp_path / "out").iterdir(), key=lambda f: [".mp4", ".jpg", ".txt"].index(f.suffix))
    assert clip.name == "i-lost-the-cops-then-crashed.mp4" and clip.read_bytes()[4:8] == b"ftyp"
    assert picture.read_bytes()[:2] == b"\xff\xd8" and "Tags: GTA 6" in text.read_text()
    assert main(["post", "make", "77", "1", "9"]) == 1 and "no such recording" in capsys.readouterr().err


def _recorded(db, profile, recording) -> int:
    from gameplay_search.db import save_events
    from gameplay_search.indexer import Indexer
    from gameplay_search.rules import Event

    number = Indexer(db, profile, None, lambda _: None).add(recording)
    save_events(db, number, [Event("escaped_police", 25.0, 25.0, 0.95), Event("crash", 31.4, 31.4, 0.9)])
    return number


def _post(db, number: int) -> dict:
    return db.execute("select * from posts where id = %s", [number]).fetchone()
