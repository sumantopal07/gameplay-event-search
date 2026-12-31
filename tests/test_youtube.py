"""Uploading, against a pretend Google: sign-in, a big file in pieces, broken connections, and never twice."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from gameplay_search import db as database
from gameplay_search import publish, youtube
from tests.test_publish import _post, _recorded

PIECE = 256 * 1024


class Google:
    """Keeps what it gets, and can be told to misbehave."""

    def __init__(self):
        self.videos: list[dict] = []
        self.uploads: dict[str, dict] = {}
        self.thumbnails: dict[str, bytes] = {}
        self.asked: list[tuple[str, dict]] = []
        self.break_after: int | None = None  # answer 503 this many pieces from now
        self.forget = False  # no longer knows any upload
        self.privacy: str | None = None  # what it makes of the wish
        self.thumbnail_status = 200
        self.handle = "@tester"
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def body(self) -> bytes:
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def answer(self, status: int, data: dict | None = None, **headers):
                raw = json.dumps(data or {}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                assert self.headers["Authorization"] == "Bearer access"
                self.answer(200, {"items": [{"id": "UC1", "snippet": {"title": "Tester", "customUrl": outer.handle}}]})

            def do_POST(self):
                where, body = urlparse(self.path), self.body()
                if where.path == "/token":
                    said = {k: v[0] for k, v in parse_qs(body.decode()).items()}
                    outer.asked.append(("token", said))
                    if said.get("code") == "bad" or said.get("refresh_token") == "ended":
                        return self.answer(400, {"error": "invalid_grant"})
                    return self.answer(200, {"access_token": "access", "refresh_token": "lasting"})
                assert self.headers["Authorization"] == "Bearer access"
                if where.path.endswith("/thumbnails/set"):
                    outer.thumbnails[parse_qs(where.query)["videoId"][0]] = body
                    return self.answer(outer.thumbnail_status, {"error": {"message": "no", "errors": []}})
                name = f"up{len(outer.uploads)}"
                size = int(self.headers["X-Upload-Content-Length"])
                outer.uploads[name] = {"about": json.loads(body), "size": size, "data": b""}
                self.answer(200, {}, Location=f"{outer.url}/session/{name}")

            def do_PUT(self):
                data, upload = self.body(), outer.uploads.get(self.path.rsplit("/", 1)[1])
                if outer.forget or upload is None:
                    return self.answer(404)
                asked = self.headers["Content-Range"]
                if not asked.startswith("bytes */"):
                    if outer.break_after == 0:
                        outer.break_after = None
                        return self.answer(503)
                    outer.break_after = None if outer.break_after is None else outer.break_after - 1
                    begin = int(asked.split()[1].split("-")[0])
                    assert begin == len(upload["data"]), "a piece came twice or was left out"
                    upload["data"] += data
                if len(upload["data"]) < upload["size"]:
                    there = {"Range": f"bytes=0-{len(upload['data']) - 1}"} if upload["data"] else {}
                    return self.answer(308, {}, **there)
                if "video" not in upload:
                    status = {"privacyStatus": outer.privacy or upload["about"]["status"]["privacyStatus"]}
                    upload["video"] = {"id": f"vid{len(outer.videos)}", "status": status}
                    outer.videos.append(upload)
                self.answer(200, upload["video"])

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def google(monkeypatch, settings, tmp_path):
    pretend = Google()
    monkeypatch.setattr(youtube, "TOKEN", f"{pretend.url}/token")
    monkeypatch.setattr(youtube, "API", pretend.url)
    monkeypatch.setattr(youtube, "BLOCK", PIECE)
    monkeypatch.setattr(youtube.time, "sleep", lambda _: None)
    settings(YOUTUBE_CHANNEL="@tester")
    client = tmp_path / "client.json"
    client.write_text(json.dumps({"installed": {"client_id": "me", "client_secret": "hush", "auth_uri": "x"}}))
    youtube.take_client(client)
    youtube.disconnect()
    yield pretend
    pretend.http.shutdown()
    pretend.http.server_close()


def person(code="good", state=None):
    """Somebody who presses "Allow" in the browser."""

    def opens(address: str):
        ask = {k: v[0] for k, v in parse_qs(urlparse(address).query).items()}
        assert ask["code_challenge_method"] == "S256" and "youtube.upload" in ask["scope"]
        back = {"state": state or ask["state"]} | ({"code": code} if code else {"error": "access_denied"})
        threading.Thread(target=lambda: httpx.get(ask["redirect_uri"], params=back)).start()

    return opens


@pytest.fixture
def ready(google, db, profile, recording, tmp_path):
    youtube.connect(person(), lambda _: None)
    number = _recorded(db, profile, recording)
    post = publish.draft(db, number, publish.chosen(db, number, 18, 37))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(bytes(range(256)) * 4096)  # one megabyte, four pieces
    return post, clip


def test_connecting_remembers_the_channel_and_keeps_secrets_private(google):
    said = []
    assert youtube.connect(person(), said.append)["handle"] == "@tester"
    assert youtube.channel()["title"] == "Tester"
    folder = youtube._folder()
    assert all((folder / name).stat().st_mode & 0o077 == 0 for name in ("client.json", "token.json"))
    assert "hush" not in " ".join(said) and "lasting" not in " ".join(said)
    youtube.disconnect()
    assert youtube.channel() is None


def test_another_channel_is_refused(google):
    google.handle = "@somebody"
    with pytest.raises(youtube.YouTubeError, match="@tester"):
        youtube.connect(person(), lambda _: None)
    assert youtube.channel() is None


def test_a_no_in_the_browser_and_a_stranger_at_the_door(google):
    with pytest.raises(youtube.YouTubeError, match="access_denied"):
        youtube.connect(person(code=None), lambda _: None)
    with pytest.raises(youtube.YouTubeError, match="Nobody answered"):  # the wrong state is not our answer
        youtube.connect(person(state="stranger"), lambda _: None, wait=0.6)


def test_only_a_desktop_client_file_is_taken(google, tmp_path):
    wrong = tmp_path / "web.json"
    wrong.write_text(json.dumps({"web": {"client_id": "x"}}))
    with pytest.raises(youtube.YouTubeError, match="Desktop app"):
        youtube.take_client(wrong)


def test_the_whole_way_up(google, db, ready):
    post, clip = ready
    publish.change(db, post, title="Lost them", description="Finally.", tags=["escape"], privacy="unlisted")
    said = []
    done = youtube.upload(db, post, clip, b"picture", said.append)
    (video,) = google.videos
    assert video["data"] == clip.read_bytes() and google.thumbnails == {"vid0": b"picture"}
    assert video["about"]["snippet"] == {
        "title": "Lost them",
        "description": "Finally.",
        "tags": ["escape"],
        "categoryId": "20",
    }
    assert video["about"]["status"]["privacyStatus"] == "unlisted"
    assert video["about"]["status"]["selfDeclaredMadeForKids"] is False
    assert done == {"video_id": "vid0", "url": "https://youtu.be/vid0", "note": ""} and "Uploaded 50%" in said
    row = _post(db, post)
    assert row["state"] == "uploaded" and row["video_id"] == "vid0" and row["uploaded_at"]
    with pytest.raises(youtube.YouTubeError, match="online already"):
        youtube.upload(db, post, clip, b"")
    with pytest.raises(publish.PostError, match="YouTube Studio"):
        publish.change(db, post, title="Too late")
    assert len(google.videos) == 1


def test_a_short_break_does_not_matter(google, db, ready):
    post, clip = ready
    google.break_after = 2
    youtube.upload(db, post, clip, b"p")
    assert len(google.uploads) == 1 and google.videos[0]["data"] == clip.read_bytes()


def test_a_long_break_goes_on_where_it_was(google, db, ready, monkeypatch):
    post, clip = ready
    real = youtube.httpx.put
    sent = []

    def cable_pulled(url, **how):
        if how.get("content") and len(sent) >= 2:
            raise httpx.ConnectError("no network")
        if how.get("content"):
            sent.append(1)
        return real(url, **how)

    monkeypatch.setattr(youtube.httpx, "put", cable_pulled)
    with pytest.raises(youtube.YouTubeError, match="carries on"):
        youtube.upload(db, post, clip, b"p")
    assert _post(db, post)["state"] == "draft" and "carries on" in _post(db, post)["note"]
    monkeypatch.setattr(youtube.httpx, "put", real)
    youtube.upload(db, post, clip, b"p")
    assert len(google.uploads) == 1 and google.videos[0]["data"] == clip.read_bytes()


def test_an_upload_that_google_forgot_starts_anew(google, db, ready):
    post, clip = ready
    size = clip.stat().st_size
    db.execute("update posts set session = %s where id = %s", [f"{size} {google.url}/session/gone", post])
    youtube.upload(db, post, clip, b"p")
    assert len(google.videos) == 1
    db.execute("update posts set state = 'draft', session = %s", [f"5 {google.url}/session/other-file"])
    youtube.upload(db, post, clip, b"p")  # another file than last time: the old upload is of no use
    assert google.videos[1]["data"] == clip.read_bytes()


def test_two_clicks_make_one_video(google, db, ready):
    post, clip = ready
    with database.connect() as other:
        other.execute("select pg_advisory_lock(7203, %s)", [post])
        with pytest.raises(youtube.YouTubeError, match="right now"):
            youtube.upload(db, post, clip, b"p")
    assert google.uploads == {}


def test_not_too_many_a_day(google, db, ready, settings):
    post, clip = ready
    settings(YOUTUBE_PER_DAY="1")
    db.execute(
        "insert into posts (recording_id, starts, ends, title, description, thumbnail, written_by, state, uploaded_at) "
        "values (1, 0, 9, 'x', 'x', 1, 'rules', 'uploaded', now() - interval '3 hours')"
    )
    with pytest.raises(youtube.YouTubeError, match="limit is 1"):
        youtube.upload(db, post, clip, b"p")
    db.execute("update posts set uploaded_at = now() - interval '30 hours' where state = 'uploaded'")
    youtube.upload(db, post, clip, b"p")


def test_what_youtube_changes_is_told(google, db, ready):
    post, clip = ready
    google.privacy, google.thumbnail_status = "private", 403
    publish.change(db, post, privacy="public")
    note = youtube.upload(db, post, clip, b"p")["note"]
    assert "made it private instead of public" in note and "youtube.com/verify" in note


def test_a_permission_that_ended_says_what_to_do(google, db, ready):
    post, clip = ready
    youtube._write("token.json", {"refresh_token": "ended", "channel": {"title": "T", "handle": "@tester", "id": "1"}})
    with pytest.raises(youtube.YouTubeError, match="youtube connect"):
        youtube.upload(db, post, clip, b"p")
    assert _post(db, post)["state"] == "draft" and google.uploads == {}


def test_the_command_asks_before_it_uploads(google, db, ready, capsys, monkeypatch):
    from gameplay_search.cli import main

    post, _ = ready
    monkeypatch.setattr("builtins.input", lambda question: print(question) or "n")
    assert main(["post", "upload", str(post)]) == 0
    assert "Upload this to Tester (@tester) as private? (y/n)" in capsys.readouterr().out and google.uploads == {}
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["post", "upload", str(post), "--privacy", "unlisted"]) == 0
    assert "https://youtu.be/vid0" in capsys.readouterr().out
    assert google.videos[0]["data"][4:8] == b"ftyp" and google.thumbnails["vid0"][:2] == b"\xff\xd8"
    assert google.videos[0]["about"]["status"]["privacyStatus"] == "unlisted"
    assert main(["post", "upload", str(post), "--yes"]) == 1  # never twice
    assert main(["post", "list"]) == 0 and "youtu.be/vid0" in capsys.readouterr().out
