"""Uploads approved clips to one YouTube channel, through Google's official API.

It needs two things that only the owner of the channel can give: a client file from Google Cloud (once), and
their "yes" in the browser (once). Both stay in data/youtube on this computer. Uploads can be interrupted and
carry on where they were, and the same post is never uploaded twice.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from .config import settings

SCOPES = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"
LOGIN, TOKEN = "https://accounts.google.com/o/oauth2/v2/auth", "https://oauth2.googleapis.com/token"
API = "https://www.googleapis.com"
BLOCK = 8 * 1024 * 1024  # sent at once; Google wants a multiple of 256 KB
GAMING = "20"  # YouTube's number for the category


class YouTubeError(RuntimeError):
    pass


def _folder() -> Path:
    folder = settings().home / "youtube"
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    return folder


def _write(name: str, data: dict) -> None:
    path = _folder() / name
    part = path.with_suffix(".part")
    with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf8") as file:
        json.dump(data, file, indent=1)
    part.replace(path)


def _read(name: str) -> dict | None:
    path = _folder() / name
    return json.loads(path.read_text("utf8")) if path.is_file() else None


# ---- connecting the channel, once -----------------------------------------------------------------


def take_client(path: str | Path) -> None:
    """Copies the client file that Google Cloud lets you download. It must be made for a desktop app."""
    try:
        client = json.loads(Path(path).expanduser().read_text("utf8"))["installed"]
        _write("client.json", {"client_id": client["client_id"], "client_secret": client["client_secret"]})
    except (KeyError, TypeError, ValueError):
        raise YouTubeError(
            "That is not a client file for a desktop app. In Google Cloud choose Credentials, Create credentials, "
            "OAuth client ID, and as the type: Desktop app. Then download the JSON file."
        ) from None


def connect(open_page=webbrowser.open, say=print, wait: float = 300) -> dict:
    """Asks the owner in the browser, then remembers the channel."""
    client = _read("client.json")
    if not client:
        raise YouTubeError("There is no client file yet. See the README, chapter YouTube.")
    state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    answer: dict = {}
    done = threading.Event()

    class Back(BaseHTTPRequestHandler):
        def do_GET(self):
            said = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            fits = secrets.compare_digest(said.get("state", ""), state)
            self.send_response(200 if fits else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Done. You can close this tab." if fits else b"This is not the answer to our question.")
            if fits:
                answer.update(said)
                done.set()

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Back)
    here = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        ask = {
            "client_id": client["client_id"],
            "redirect_uri": here,
            "response_type": "code",
            "scope": SCOPES,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
            "access_type": "offline",
            "prompt": "consent select_account",
        }
        address = f"{LOGIN}?{urlencode(ask)}"
        say(f"Sign in with the account of your channel. If the browser does not open, go to:\n{address}")
        open_page(address)
        if not done.wait(wait):
            raise YouTubeError("Nobody answered in the browser")
    finally:
        server.shutdown()
        server.server_close()
    if "code" not in answer:
        raise YouTubeError(f"Google said no: {answer.get('error', 'no reason given')}")
    token = _token(
        {"grant_type": "authorization_code", "code": answer["code"], "code_verifier": verifier, "redirect_uri": here}
    )
    if "refresh_token" not in token:
        raise YouTubeError("Google gave no lasting permission. Try again.")
    channel = _channel(token["access_token"])
    wanted = settings().youtube_channel.lower().lstrip("@")
    if wanted and channel["handle"].lower().lstrip("@") != wanted:
        raise YouTubeError(
            f"You signed in to {channel['title']} ({channel['handle']}), but YOUTUBE_CHANNEL in .env is @{wanted}. "
            "Nothing was saved. Connect again and choose the other account or channel."
        )
    _write("token.json", {"refresh_token": token["refresh_token"], "channel": channel})
    return channel


def has_client() -> bool:
    return (_folder() / "client.json").is_file()


def channel() -> dict | None:
    """The connected channel, or nothing."""
    saved = _read("token.json")
    return saved["channel"] if saved else None


def disconnect() -> None:
    (_folder() / "token.json").unlink(missing_ok=True)


def _token(about: dict) -> dict:
    client = _read("client.json") or {}
    try:
        answer = httpx.post(TOKEN, data={**client, **about}, timeout=30)
    except httpx.HTTPError as bad:
        raise YouTubeError(f"Could not reach Google: {type(bad).__name__}") from None
    if answer.status_code != 200:
        why = answer.json().get("error", answer.status_code) if "json" in answer.headers.get("content-type", "") else ""
        if why == "invalid_grant":
            raise YouTubeError("The permission has ended. Connect the channel again: gsearch youtube connect")
        raise YouTubeError(f"Google did not accept the sign-in: {why or answer.status_code}")
    return answer.json()


def _access() -> str:
    saved = _read("token.json")
    if not saved:
        raise YouTubeError("No channel is connected yet. Run: gsearch youtube connect")
    return _token({"grant_type": "refresh_token", "refresh_token": saved["refresh_token"]})["access_token"]


def _why(answer: httpx.Response) -> str:
    """What went wrong, in Google's words, without the request itself."""
    try:
        error = answer.json()["error"]
        reasons = [e.get("reason", "") for e in error.get("errors", [])]
        return f"{error.get('message', '')} ({', '.join(r for r in reasons if r) or answer.status_code})"
    except (ValueError, KeyError, TypeError, AttributeError):
        return f"error {answer.status_code}"


def _channel(access: str) -> dict:
    answer = httpx.get(
        f"{API}/youtube/v3/channels",
        params={"part": "snippet", "mine": "true"},
        headers={"Authorization": f"Bearer {access}"},
        timeout=30,
    )
    if answer.status_code != 200:
        raise YouTubeError(f"Could not read the channel: {_why(answer)}")
    items = answer.json().get("items") or []
    if not items:
        raise YouTubeError("This account has no YouTube channel")
    about = items[0]
    return {"id": about["id"], "title": about["snippet"]["title"], "handle": about["snippet"].get("customUrl", "")}


# ---- uploading what was approved ---------------------------------------------------------------------


def upload(db, post: int, clip: Path, picture: bytes, say=lambda text: None) -> dict:
    """Sends one approved post. `clip` is the finished video and `picture` its thumbnail."""
    free = db.execute("select pg_try_advisory_lock(7203, %s) as ok", [post]).fetchone()["ok"]
    if not free:  # two clicks must not make two videos
        raise YouTubeError("This one is being uploaded right now")
    try:
        row = db.execute("select * from posts where id = %s", [post]).fetchone()
        if not row:
            raise YouTubeError("There is no such post")
        if row["state"] == "uploaded":
            raise YouTubeError("This one is online already")
        _not_too_many(db, post)
        db.execute("update posts set state = 'uploading', note = '' where id = %s", [post])
        try:
            access = _access()
            video = _video(db, access, row, clip, say)
        except (YouTubeError, httpx.HTTPError, OSError) as bad:
            text = str(bad) if isinstance(bad, YouTubeError) else f"The connection failed: {type(bad).__name__}"
            db.execute("update posts set state = 'draft', note = %s where id = %s", [text, post])
            raise YouTubeError(text) from None
        notes = []
        shown = (video.get("status") or {}).get("privacyStatus", row["privacy"])
        if shown != row["privacy"]:
            notes.append(f"YouTube made it {shown} instead of {row['privacy']}. You can change that in YouTube Studio.")
        db.execute(  # saved before anything else can go wrong, so it is never sent twice
            "update posts set state = 'uploaded', video_id = %s, session = '', uploaded_at = %s where id = %s",
            [video["id"], datetime.now().astimezone(), post],
        )
        say("Setting the thumbnail")
        notes += _thumbnail(access, video["id"], picture)
        db.execute("update posts set note = %s where id = %s", [" ".join(notes), post])
        return {"video_id": video["id"], "url": f"https://youtu.be/{video['id']}", "note": " ".join(notes)}
    finally:
        db.execute("select pg_advisory_unlock(7203, %s)", [post])


def _not_too_many(db, post: int) -> None:
    limit = settings().youtube_per_day
    today = db.execute(
        "select count(*) as n from posts where state in ('uploading', 'uploaded') and id <> %s "
        "and coalesce(uploaded_at, now()) > now() - interval '24 hours'",
        [post],
    ).fetchone()["n"]
    if today >= limit:
        raise YouTubeError(
            f"{today} videos went up in the last 24 hours, and the limit is {limit}. Many uploads at once look like "
            "spam to YouTube. YOUTUBE_PER_DAY in .env changes it."
        )


def _video(db, access: str, row: dict, clip: Path, say) -> dict:
    """Uploads the clip, going on where an upload of the same file was cut off."""
    size = clip.stat().st_size
    length, _, session = row["session"].partition(" ")
    if length != str(size):
        session = ""
    for _ in range(2):  # Google forgets an unfinished upload after a week; then it starts anew
        if not session:
            session = _begin(access, row, size)
            db.execute("update posts set session = %s where id = %s", [f"{size} {session}", row["id"]])
        video = _send(session, clip, size, say)
        if video is not None:
            return video
        session = ""
    raise YouTubeError("Google closed the upload twice. Try again later.")


def _thumbnail(access: str, video: str, picture: bytes) -> list[str]:
    """Sets the picture. When that fails the video is still fine, so it only leaves a note."""
    try:
        answer = httpx.post(
            f"{API}/upload/youtube/v3/thumbnails/set",
            params={"videoId": video, "uploadType": "media"},
            headers={"Authorization": f"Bearer {access}", "Content-Type": "image/jpeg"},
            content=picture,
            timeout=120,
        )
    except httpx.HTTPError as bad:
        return [f"The thumbnail was not taken: {type(bad).__name__}. You can set it in YouTube Studio."]
    if answer.status_code == 200:
        return []
    if answer.status_code == 403:
        return ["The thumbnail was not taken. YouTube wants to see your phone number once: https://youtube.com/verify"]
    return [f"The thumbnail was not taken: {_why(answer)}. You can set it in YouTube Studio."]


def _begin(access: str, row: dict, size: int) -> str:
    about = {
        "snippet": {
            "title": row["title"],
            "description": row["description"],
            "tags": row["tags"],
            "categoryId": GAMING,
        },
        "status": {
            "privacyStatus": row["privacy"],
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": False,
        },
        "paidProductPlacementDetails": {"hasPaidProductPlacement": False},
    }
    answer = httpx.post(
        f"{API}/upload/youtube/v3/videos",
        params={"uploadType": "resumable", "part": "snippet,status,paidProductPlacementDetails"},
        headers={
            "Authorization": f"Bearer {access}",
            "X-Upload-Content-Type": "video/mp4",
            "X-Upload-Content-Length": str(size),
        },
        json=about,
        timeout=60,
    )
    if answer.status_code != 200 or "location" not in answer.headers:
        raise YouTubeError(f"YouTube did not take the video: {_why(answer)}")
    return answer.headers["location"]


def _send(session: str, clip: Path, size: int, say, patience: int = 6) -> dict | None:
    """Sends the file piece by piece. Returns the video, or None when Google no longer knows this upload."""
    at, failed = _reached(session, size), 0
    if isinstance(at, dict) or at is None:
        return at
    with clip.open("rb") as file:
        while True:
            file.seek(at)
            block = file.read(BLOCK)
            try:
                answer = httpx.put(
                    session,
                    content=block,
                    headers={"Content-Range": f"bytes {at}-{at + len(block) - 1}/{size}"},
                    timeout=300,
                )
                status = answer.status_code
            except httpx.HTTPError:
                status = 0
            if status in (200, 201):
                return answer.json()
            if status == 308:
                at, failed = _after(answer), 0
                say(f"Uploaded {100 * at // size}%")
                continue
            if status in (404, 410):
                return None
            if status and status < 500 and status != 429:
                raise YouTubeError(f"YouTube stopped the upload: {_why(answer)}")
            failed += 1
            if failed > patience:
                raise YouTubeError("The connection keeps breaking. Press Upload again later, it carries on from here.")
            time.sleep(min(2**failed, 30))
            at = _reached(session, size)
            if isinstance(at, dict) or at is None:
                return at


def _reached(session: str, size: int) -> int | dict | None:
    """How much of the file Google has. The finished video, if it has everything."""
    for attempt in range(4):
        try:
            answer = httpx.put(session, headers={"Content-Range": f"bytes */{size}"}, timeout=60)
        except httpx.HTTPError:
            time.sleep(2**attempt)
            continue
        if answer.status_code in (200, 201):
            return answer.json()
        if answer.status_code == 308:
            return _after(answer)
        if answer.status_code in (404, 410):
            return None
        time.sleep(2**attempt)
    raise YouTubeError("Could not reach YouTube")


def _after(answer: httpx.Response) -> int:
    has = answer.headers.get("range", "")  # "bytes=0-524287"
    return int(has.rsplit("-", 1)[1]) + 1 if "-" in has else 0
