import pytest
from fastapi.testclient import TestClient

from gameplay_search import db as database
from gameplay_search import local_model, picker
from gameplay_search.indexer import Indexer
from gameplay_search.vision import VisionError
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
    settings(VIDEO_MODEL="none")
    client = TestClient(create())
    assert client.post("/api/add", json={"path": f'"{recording}"'}, headers=OURS).json() == {"started": 1}
    state = _wait(client)
    assert state["error"] == "" and state["recordings"][0]["events"] >= 6


def _wait(client) -> dict:
    import time

    for _ in range(600):
        state = client.get("/api/state").json()
        if state["work"] is None:
            return state
        time.sleep(0.1)
    raise AssertionError("still busy")


def test_choosing_files_in_the_window(db, recording, settings, monkeypatch):
    settings(VIDEO_MODEL="none")
    client, answers = TestClient(create()), [[], [recording]]
    monkeypatch.setattr(picker, "choose", lambda: answers.pop(0))
    assert client.post("/api/choose").status_code == 403  # only our own page may open windows
    assert client.post("/api/choose", headers=OURS).json() == {"started": 0}  # Cancel
    assert _wait(client)["recordings"] == []
    assert client.post("/api/choose", headers=OURS).json() == {"started": 1}
    state = _wait(client)
    assert state["error"] == "" and state["recordings"][0]["events"] >= 6


def test_the_button_is_only_there_where_a_window_can_open(page, monkeypatch):
    monkeypatch.setattr(picker, "available", lambda: False)
    assert page.get("/api/state").json()["can_choose"] is False
    monkeypatch.setattr(picker, "available", lambda: True)
    assert page.get("/api/state").json()["can_choose"] is True


def test_a_folder_and_an_empty_box(db, recording, settings, tmp_path):
    settings(VIDEO_MODEL="none")
    client = TestClient(create())
    empty = client.post("/api/add", json={"path": " "}, headers=OURS)
    assert empty.status_code == 400 and empty.json()["detail"].startswith("The box is empty")
    (tmp_path / "a.mp4").symlink_to(recording)
    (tmp_path / "._a.mp4").write_bytes(b"what macOS leaves on pen drives")
    for name in ("broken.mp4", "worse.webm"):
        (tmp_path / name).write_bytes(b"not a video")
    assert client.post("/api/add", json={"path": str(tmp_path)}, headers=OURS).json() == {"started": 3}
    state = _wait(client)
    assert len(state["recordings"]) == 1
    assert "broken.mp4" in state["error"] and "worse.webm" in state["error"] and "._a" not in state["error"]


def test_setting_up_the_video_model_and_watching_again(db, recording, settings, server, monkeypatch):
    """One button gets the model, another lets it look at what was read without it. No restart in between."""
    import json

    there, looks = (
        [],
        json.dumps({"scenes": [{"start": 0, "end": 30, "text": "A white boat on blue water"}], "moments": []}),
    )
    nothing = json.dumps({"what_happens": "Nothing much", "events": []})
    s = server(
        lambda path, body: (
            (200, {"models": [{"name": "small:4b"}] if there else []})
            if path == "/api/tags"
            else (
                200,
                {"message": {"content": looks if "scenes" in body["format"]["properties"] else nothing}},
            )
        )
    )
    settings(VIDEO_MODEL="auto", OLLAMA_URL=s.url, OLLAMA_MODEL="small:4b")
    client = TestClient(create())
    client.post("/api/add", json={"path": str(recording)}, headers=OURS)
    (r,) = _wait(client)["recordings"]
    state = client.get("/api/state").json()
    assert state["model"] is None and state["free_model"] == "small:4b" and not r["unwatched"]
    assert client.post(f"/api/recordings/{r['id']}/watch", headers=OURS).status_code == 400
    assert client.post("/api/search", json={"sentence": "white boat"}, headers=OURS).json()["checked"] is False
    assert client.post("/api/model").status_code == 403

    monkeypatch.setattr(local_model, "prepare", lambda say: (say("Downloading"), there.append(1)))
    client.post("/api/model", headers=OURS)
    state = _wait(client)
    assert state["model"] == "small:4b" and state["error"] == "" and state["recordings"][0]["unwatched"]
    client.post(f"/api/recordings/{r['id']}/watch", headers=OURS)
    state = _wait(client)
    assert state["error"] == "" and not state["recordings"][0]["unwatched"] and len(state["recordings"]) == 1
    answer = client.post("/api/search", json={"sentence": "white boat"}, headers=OURS).json()
    assert answer["checked"] and answer["results"][0]["steps"][0]["title"] == "Scene"


def test_a_setup_that_fails_is_explained_on_the_page(page, settings, monkeypatch):
    def fails(say):
        raise VisionError("This Ollama is too old")

    monkeypatch.setattr(local_model, "prepare", fails)
    page.post("/api/model", headers=OURS)
    assert "too old" in _wait(page)["error"]


def test_removing_a_recording_keeps_the_file(page, db, recording):
    (r,) = page.get("/api/state").json()["recordings"]
    assert page.delete(f"/api/recordings/{r['id']}").status_code == 403
    assert page.delete(f"/api/recordings/{r['id']}", headers=OURS).json() == {"removed": True}
    assert page.get("/api/state").json()["recordings"] == [] and recording.is_file()
    assert page.delete(f"/api/recordings/{r['id']}", headers=OURS).status_code == 404


def test_what_the_page_says_about_an_unplugged_drive(page, db):
    db.execute("update recordings set path = '/Volumes/No such stick/PS5/clip.webm'")
    (r,) = page.get("/api/state").json()["recordings"]
    assert r["missing"].startswith("Plug in “No such stick”")
    db.execute("update recordings set path = '/moved/clip.webm'")
    assert "no longer where it was" in page.get("/api/state").json()["recordings"][0]["missing"]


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


# ---- posts for YouTube ----

from tests.test_youtube import google, person, ready  # noqa: E402, F401


def _wait(client, key="work"):
    import time

    for _ in range(600):
        state = client.get("/api/state").json()
        if state[key] is None:
            return state
        time.sleep(0.1)
    raise AssertionError("still busy")


def test_from_search_to_post_to_youtube(google, page, monkeypatch):  # noqa: F811
    from gameplay_search import youtube

    a = page.post("/api/search", json={"sentence": "lost the cops"}, headers=OURS).json()["results"][0]
    stretch = {"recording": a["recording"], "start": a["start"], "end": a["end"]}
    assert page.post("/api/posts", json=stretch, headers=OURS).json() == {"started": True}
    assert _wait(page)["error"] == ""
    d = page.get("/api/posts").json()
    (p,) = d["posts"]
    assert d["channel"] is None and d["can_connect"] and p["state"] == "draft" and "session" not in p
    assert page.get(f"/thumbnail/{p['recording_id']}/{p['thumbnail']}.jpg").content[:2] == b"\xff\xd8"

    seen = {k: p[k] for k in ("title", "description", "tags", "thumbnail", "privacy")}
    seen["title"] = "Gone in 5 seconds"
    assert page.put(f"/api/posts/{p['id']}", json=seen, headers=OURS).json() == {"saved": True}
    too_long = page.put(f"/api/posts/{p['id']}", json={**seen, "title": "x" * 120}, headers=OURS)
    assert too_long.status_code == 400 and "characters" in too_long.json()["detail"]
    early = page.post(f"/api/posts/{p['id']}/upload", json=seen, headers=OURS)
    assert early.status_code == 400 and "Connect" in early.json()["detail"]

    monkeypatch.setattr(youtube.connect, "__defaults__", (person(), print, 300))
    assert page.post("/api/youtube/connect", json={"path": ""}, headers=OURS).json() == {"started": True}
    assert _wait(page, "online")["online_error"] == ""
    assert page.get("/api/posts").json()["channel"]["handle"] == "@tester"

    seen |= {"privacy": "unlisted", "title": "Gone in 6 seconds"}  # changed on the page a moment before the click
    page.post(f"/api/posts/{p['id']}/upload", json=seen, headers=OURS)
    assert _wait(page, "online")["online_error"] == ""
    (video,) = google.videos
    assert video["about"]["snippet"]["title"] == "Gone in 6 seconds"
    assert video["about"]["status"]["privacyStatus"] == "unlisted" and video["data"][4:8] == b"ftyp"
    (p,) = page.get("/api/posts").json()["posts"]
    assert p["state"] == "uploaded" and p["video_id"] == "vid0"
    page.post(f"/api/posts/{p['id']}/upload", json=seen, headers=OURS)
    _wait(page, "online")
    assert len(google.videos) == 1
    page.delete("/api/youtube", headers=OURS)
    assert page.get("/api/posts").json()["channel"] is None


def test_suggesting_and_dropping(page):
    assert page.post("/api/posts/suggest", headers=OURS).json() == {"started": True}
    assert _wait(page)["error"] == ""
    (p,) = page.get("/api/posts").json()["posts"]
    page.delete(f"/api/posts/{p['id']}", headers=OURS)
    assert page.get("/api/posts").json()["posts"] == []
    page.post("/api/posts/suggest", headers=OURS)
    assert "nothing new" in _wait(page)["error"]


def test_other_websites_cannot_post(page):
    for method, where in (
        ("POST", "/api/posts/suggest"),
        ("POST", "/api/posts/1/upload"),
        ("POST", "/api/youtube/connect"),
        ("DELETE", "/api/youtube"),
        ("PUT", "/api/posts/1"),
    ):
        assert page.request(method, where, json={}).status_code == 403, where
    wrong = page.post("/api/posts", json={"recording": 1, "start": 5, "end": 9000}, headers=OURS)
    assert wrong.status_code == 400 and "outside" in wrong.json()["detail"]
