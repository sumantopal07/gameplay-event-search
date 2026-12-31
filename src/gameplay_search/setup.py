"""Downloads the small models once, and checks that everything on this computer works."""

from __future__ import annotations

import hashlib
import shutil
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from .config import settings

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


class SetupError(RuntimeError):
    pass


# name -> (address, checksum, files to keep, folder or file name)
DOWNLOADS = {
    "tagger": (
        f"{BASE}/audio-tagging-models/sherpa-onnx-ced-tiny-audio-tagging-2024-04-19.tar.bz2",
        "84baf315b57d61aa69480c4fee878dab54cbc7be3e877db334e65d8b087e23c3",
        ("model.int8.onnx", "class_labels_indices.csv"),
        "sound-tagger",
        "names sounds, 27 MB",
    ),
    "speech": (
        f"{BASE}/asr-models/sherpa-onnx-whisper-base.en.tar.bz2",
        "475bc7052ce299c007f6d5d5407ba8601f819a2867f6eecee510ed17df581542",
        ("base.en-encoder.int8.onnx", "base.en-decoder.int8.onnx", "base.en-tokens.txt"),
        "whisper-base-en",
        "writes down speech, 199 MB",
    ),
    # The two files we need come out of the WordLlama package; its program code is not used.
    "sentences": (
        "https://files.pythonhosted.org/packages/3a/c2/0592e33f12045f26a5cc5a5618aef028428dae6d4cc8d3900bbfba7ecc47/"
        "wordllama-0.4.0.post1.tar.gz",
        "133664bc6fd0c73c8a4350b075419329708ee1f17a21ee4bd3ee47b3b0a83bb5",
        ("l2_supercat_256.safetensors", "l2_supercat_tokenizer_config.json"),
        "wordllama",
        "matches sentences, 18 MB",
    ),
    "vad": (
        f"{BASE}/asr-models/silero_vad.onnx",
        "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        (),
        "silero_vad.onnx",
        "finds speech, 1 MB",
    ),
}


def models(*names: str, say: Callable[[str], None] = print) -> dict[str, Path]:
    """Where the models are. Downloads whatever is missing."""
    out = {}
    for name in names or DOWNLOADS:
        address, checksum, keep, target, about = DOWNLOADS[name]
        place = settings().models / target
        if not (all((place / f).is_file() for f in keep) if keep else place.is_file()):
            say(f"Downloading a model ({about})")
            _download(address, checksum, keep, place)
        out[name] = place
    return out


def _download(address: str, checksum: str, keep: tuple[str, ...], place: Path) -> None:
    place.parent.mkdir(parents=True, exist_ok=True)
    part = place.parent / f"{place.name}.part"
    _fetch(address, part)
    with part.open("rb") as file:
        right = hashlib.file_digest(file, "sha256").hexdigest() == checksum
    if not right:
        part.unlink()
        raise SetupError(f"{address} is not the file we expect, so it was not used. Run this again to fetch it anew.")
    if not keep:
        part.replace(place)
        return
    with tempfile.TemporaryDirectory(dir=place.parent) as folder:
        ready = Path(folder) / "ready"
        ready.mkdir()
        with tarfile.open(part) as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name in keep:
                    with archive.extractfile(member) as source, (ready / name).open("wb") as target:
                        shutil.copyfileobj(source, target)
        missing = [f for f in keep if not (ready / f).is_file()]
        if missing:
            raise SetupError(f"{address} does not contain {', '.join(missing)}")
        if place.exists():
            shutil.rmtree(place)
        ready.replace(place)
    part.unlink()


def _fetch(address: str, part: Path, tries: int = 5) -> None:
    """Downloads to a .part file. After a break it goes on from there, also when the program was closed."""
    import httpx

    failed = 0
    while True:
        done = part.stat().st_size if part.exists() else 0
        ask = {"Accept-Encoding": "identity"} | ({"Range": f"bytes={done}-"} if done else {})
        try:
            with httpx.stream("GET", address, headers=ask, follow_redirects=True, timeout=30) as answer:
                if done and answer.status_code == 416:  # nothing is left to fetch
                    return
                answer.raise_for_status()
                if answer.status_code != 206:  # this server always starts at the beginning
                    done = 0
                show = _Progress(done, done + int(answer.headers.get("Content-Length", 0)))
                with part.open("ab" if done else "wb") as out:
                    for block in answer.iter_raw(1 << 16):
                        out.write(block)
                        show.more(len(block))
                        failed = 0
                show.end()
            return
        except httpx.HTTPError as bad:
            failed += 1
            final = isinstance(bad, httpx.HTTPStatusError) and bad.response.status_code < 500
            if final or failed >= tries:
                raise SetupError(
                    f"Could not download {address}: {bad or type(bad).__name__}. Check the internet connection and "
                    "run this again. What has arrived is kept."
                ) from None
            time.sleep(failed)


class _Progress:
    """One line that counts up. Quiet when the output does not go to a terminal."""

    def __init__(self, done: int, total: int):
        self.done = self.first = done
        self.total, self.start, self.shown = total, time.monotonic(), 0.0

    def more(self, size: int) -> None:
        self.done += size
        now = time.monotonic()
        if not sys.stderr.isatty() or now - self.shown < 0.5:
            return
        self.shown = now
        speed = (self.done - self.first) / max(now - self.start, 0.001)
        text = f"  {self.done / 1e6:.0f} of {self.total / 1e6:.0f} MB"
        if now - self.start > 3 and speed and self.total:
            left = (self.total - self.done) / speed
            text += f", {left / 60:.0f} minutes left" if left > 90 else f", {left:.0f} seconds left"
        print(f"\r{text:50s}", end="", file=sys.stderr, flush=True)

    def end(self) -> None:
        if self.shown:
            print(f"\r{'':50s}\r", end="", file=sys.stderr, flush=True)


def doctor() -> list[tuple[bool, str, str]]:
    """(works, what, detail) for every part. Nothing here costs money."""
    from . import db, media, vision

    out = []

    def check(what: str, work: Callable[[], str]) -> None:
        try:
            out.append((True, what, work()))
        except Exception as bad:
            out.append((False, what, str(bad).splitlines()[0][:300] or type(bad).__name__))

    def database() -> str:
        with db.connect() as c:
            version = c.execute(
                "select version() as v, (select extversion from pg_extension where extname = 'vector') as e"
            ).fetchone()
            return f"{version['v'].split(',')[0].split(' on ')[0]} with pgvector {version['e']}"

    def screen() -> str:
        import numpy as np

        from .profile import load
        from .screen import ScreenReader

        ScreenReader(load()).watch([(0.0, np.zeros((720, 1280, 3), np.uint8))])
        return "stars, banners and notes"

    def model() -> str:
        found = vision.choose(settings())
        if found is None:
            return "none set up. Nine of the 15 events still work. Add GEMINI_API_KEY to .env, or run: gsearch model"
        return f"{found.name} ({'free, on this computer' if found.free else f'paid, limited to ${settings().max_usd_per_hour:.2f} per hour of footage'})"

    check("Video tools", lambda: media.ffmpeg())
    check("Database", database)
    check("Screen reader", screen)
    check("Small models", lambda: ", ".join(p.stem for p in models().values()))
    check("Sentence matching", lambda: __import__("gameplay_search.embed", fromlist=["embedder"]).embedder().name)
    check("Video model", model)
    return out
