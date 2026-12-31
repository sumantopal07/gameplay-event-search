import pytest
from fastapi.testclient import TestClient

from gameplay_search import db as database
from gameplay_search.indexer import Indexer
from gameplay_search.web import create

OURS = {"X-Gsearch": "1"}


@pytest.fixture
def page(db, profile, recording, settings):
    settings(VIDEO_MODEL="none")
    ix = Indexer(db, profile, None, lambda _: None)
    ix.index(ix.add(recording))
    return TestClient(create())


def test_search_clip_and_verdict(page):
    a = page.post("/api/search", json={"sentence": "someone called the cops, then I lost them"}, headers=OURS).json()
    (r,) = a["results"]
    assert r["state"] == "confirmed" and [s["event"] for s in r["steps"]] == ["crime_reported", "escaped_police"]
    assert a["plan"]["steps"][0]["titles"] == ["Crime reported"]
    clip = page.get(f"/clip/{r['recording']}/{r['start']}-{r['end']}.mp4")
    assert clip.status_code == 200 and clip.content[4:8] == b"ftyp"
    small = page.get(f"/clip/{r['recording']}/{r['start']}-{r['end']}.mp4?preview=true")
    assert small.status_code == 200 and small.content != clip.content
    part = page.get(f"/clip/{r['recording']}/{r['start']}-{r['end']}.mp4", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100  # needed to jump around in a video
    assert page.get(f"/still/{r['recording']}/5.0.jpg").content[:2] == b"\xff\xd8"
    assert page.post("/api/verdict", json={"search": a["id"], "rank": 0, "right": False}, headers=OURS).json() == {
        "saved": True
    }
    assert (
        page.post("/api/search", json={"sentence": "someone called the cops, then I lost them"}, headers=OURS).json()[
            "results"
        ]
        == []
    )


def test_state_and_timeline(page):
    state = page.get("/api/state").json()
    (r,) = state["recordings"]
    assert r["events"] >= 6 and not r["missing"] and len(state["events"]) == 15
    line = page.get(f"/api/recordings/{r['id']}").json()
    assert {s[3] for s in line["stars"]} == {"hollow", "grey", "white", "red"}


def test_labels(page):
    n = page.get("/api/state").json()["recordings"][0]["id"]
    made = page.post(
        f"/api/recordings/{n}/labels", json={"name": "crash", "start": 31.4, "end": 31.4}, headers=OURS
    ).json()
    assert [x["name"] for x in page.get(f"/api/recordings/{n}/labels").json()] == ["crash"]
    page.delete(f"/api/labels/{made['id']}", headers=OURS)
    assert page.get(f"/api/recordings/{n}/labels").json() == []


def test_other_websites_cannot_press_our_buttons(page):
    assert page.post("/api/search", json={"sentence": "busted"}).status_code == 403
    assert page.post("/api/add", json={"path": "/etc/passwd"}).status_code == 403
    assert page.get("/api/state", headers={"Host": "evil.example"}).status_code == 400


def test_wrong_input_gets_a_clear_answer(page):
    assert page.post("/api/search", json={"sentence": "  "}, headers=OURS).status_code == 400
    assert page.get("/clip/1/5-900.mp4").status_code in (400, 404)
    assert page.get("/clip/999/1-2.mp4").status_code == 404
    assert page.get("/video/999").status_code == 404
    assert page.post("/api/check", json={"search": 999, "rank": 0}, headers=OURS).status_code == 404
    assert (
        page.post("/api/add", json={"path": "/no/such/file.mp4"}, headers=OURS)
        .json()["detail"]
        .startswith("There is no file")
    )
    n = page.get("/api/state").json()["recordings"][0]["id"]
    assert (
        page.post(
            f"/api/recordings/{n}/labels", json={"name": "nonsense", "start": 1, "end": 2}, headers=OURS
        ).status_code
        == 400
    )


def test_adding_from_the_page(db, recording, settings, monkeypatch):
    import time

    settings(VIDEO_MODEL="none")
    client = TestClient(create())
    assert client.post("/api/add", json={"path": f'"{recording}"'}, headers=OURS).json() == {"started": True}
    for _ in range(600):
        state = client.get("/api/state").json()
        if state["work"] is None:
            break
        time.sleep(0.1)
    assert state["error"] == "" and state["recordings"][0]["events"] >= 6


def test_a_result_is_checked_by_the_video_model(db, profile, recording, settings, server):
    import json

    from tests.test_vision import gemini

    answers = [{"steps": [{"step": 1, "happens": "no", "why": "the car only brakes"}]}]
    s = server(gemini(answers))
    settings(VIDEO_MODEL="gemini", GEMINI_API_KEY="k", GEMINI_URL=s.url)
    ix = Indexer(db, profile, None, lambda _: None)
    number = ix.add(recording)
    database.save_events(
        db, number, [__import__("gameplay_search.rules", fromlist=["Event"]).Event("crash", 31.4, 31.4, 0.9)]
    )
    client = TestClient(create())
    a = client.post("/api/search", json={"sentence": "crashed"}, headers=OURS).json()
    assert a["results"][0]["will_check"] and a["results"][0]["state"] == "match"
    assert client.post("/api/check", json={"search": a["id"], "rank": 0}, headers=OURS).json() == {
        "state": "rejected",
        "why": "the car only brakes",
    }
    assert "crashed" in json.dumps(s.asked[0]["body"])
    assert db.execute("select stage, ok from model_calls").fetchall() == [{"stage": "check", "ok": True}]
