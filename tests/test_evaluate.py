import json

import pytest

from gameplay_search import evaluate
from gameplay_search.evaluate import Question, Score, pair
from gameplay_search.rules import Event
from gameplay_search.search import Searcher
from tests.test_search import add


def test_pairs_are_one_to_one():
    assert pair([10, 20], [10.5, 10.6, 30], 1) == [(0, 0)]
    assert len(pair([10, 11, 12], [11.5, 12.5, 10.9], 1)) == 3
    assert pair([], [1], 1) == [] == pair([1], [], 1)


def test_greedy_pairing_is_as_good_as_trying_everything():
    from itertools import permutations
    from random import Random

    random = Random(5)
    for _ in range(300):
        true = [round(random.uniform(0, 12), 1) for _ in range(random.randint(0, 5))]
        found = [round(random.uniform(0, 12), 1) for _ in range(random.randint(0, 5))]
        size = min(len(true), len(found))
        best = max(
            (
                sum(abs(t - f) <= 1 + 1e-9 for t, f in zip(a, b))
                for a in permutations(true, size)
                for b in permutations(found, size)
            ),
            default=0,
        )
        assert len(pair(true, found, 1)) == best


def test_f1():
    assert Score(8, 2, 2).f1 == pytest.approx(0.8)
    assert Score().f1 == 1.0 and Score(0, 1, 0).f1 == 0.0


def test_a_report_says_where_events_got_lost(db, profile):
    number = add(db, "one", [("busted", 100.4), ("crash", 200), ("wasted", 500)])
    db.execute(
        "insert into windows (recording_id, starts, ends, strength, hints, chosen, answer) values "
        "(%s, 296, 306, 0.5, '[]', true, %s), (%s, 396, 406, 0.1, '[]', false, null)",
        [number, json.dumps({"what_happens": "", "events": []}), number],
    )
    truth = [
        {"name": n, "start": t, "end": t}
        for n, t in (
            ("busted", 100),
            ("crash", 201),
            ("crash", 300),
            ("crash", 400),
            ("crash", 700),
            ("mission_failed", 800),
        )
    ]
    report = evaluate.score_events(db, profile, [number], {number: truth})
    assert (report.events["busted"].f1, report.events["crash"].right, report.events["crash"].missed) == (1.0, 1, 3)
    causes = {(m["event"], m["at"]): m["cause"] for m in report.mistakes}
    assert causes[("crash", 300)] == "the video model saw nothing"
    assert causes[("crash", 400)].startswith("skipped")
    assert causes[("crash", 700)].startswith("nothing pointed")
    assert causes[("mission_failed", 800)] == "not read off the screen"
    assert causes[("wasted", 500)] == "nothing like it happened then"


def test_searches_are_scored_with_and_without_an_answer(db, profile):
    add(db, "one", [("escaped_police", 100), ("crash", 110), ("busted", 900)])
    questions = [
        Question("lost the cops, then crashed right after", [{"recording": "one", "start": 90, "end": 113}], "ordered"),
        Question("got busted", [{"recording": "one", "start": 890, "end": 904}]),
        Question("got busted right after crashing", [], "none"),
        Question("got wasted", [], "none"),
        Question("crashed", [{"recording": "one", "start": 700, "end": 710}]),
    ]
    scores = evaluate.score_searches(Searcher(db, profile), questions)
    assert scores["groups"] == {
        "ordered": {"right": 1, "of": 1},
        "single": {"right": 1, "of": 2},
        "none": {"right": 2, "of": 2},
    }
    assert scores["rejection_f1"] == 1.0 and [w["say"] for w in scores["wrong"]] == ["crashed"]


def test_question_files(tmp_path):
    (tmp_path / "q.toml").write_text(
        '[[search]]\nsay = "got busted"\nanswers = [{ recording = "one", start = 1, end = 5 }]\n'
        '[[search]]\nsay = "lost the cops, then crashed"\nanswers = [{ start = 1, end = 5 }]\n'
        '[[search]]\nsay = "won the lottery"\n'
    )
    assert [q.group for q in evaluate.load_questions(tmp_path / "q.toml")] == ["single", "ordered", "none"]


def test_labels_from_a_file(db, profile, tmp_path):
    number = add(db, "one", [])
    file = tmp_path / "l.json"
    file.write_text(json.dumps([{"name": "crash", "start": 5}, {"name": "busted", "start": 9, "end": 12}]))
    assert evaluate.import_labels(db, number, file, profile) == 2 == evaluate.import_labels(db, number, file, profile)
    assert len(evaluate.labels(db, [number])[number]) == 2
    file.write_text(json.dumps([{"name": "crsh", "start": 5}]))
    with pytest.raises(ValueError, match="crsh"):
        evaluate.import_labels(db, number, file, profile)


def test_agreement_between_two_labellers(profile):
    a = evaluate.events_as_labels([Event("crash", 10, 10, 1), Event("busted", 50, 54, 1)])
    b = evaluate.events_as_labels([Event("crash", 12, 12, 1), Event("busted", 58, 60, 1)])
    assert evaluate.agreement(a, a, profile) == 1.0 and evaluate.agreement(a, b, profile) == 0.5
