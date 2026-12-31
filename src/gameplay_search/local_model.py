"""Gets the free video model ready: a new enough Ollama that runs, with the model in it.

New models need a new Ollama. An old one says so when the model is downloaded, or it crashes when the model is used.
So at the end the model has to describe a test picture, instead of us believing that everything went well.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np

from .config import settings
from .vision import VisionError

QUESTION = "What colour is the circle in this picture? Answer with one word."
BY_HAND = "Get the newest one from https://ollama.com/download, open it, then try again."


class _TooOld(Exception):
    """This Ollama cannot run the model. A newer one probably can."""


def prepare(say: Callable[[str], None] = print) -> str:
    """Does whatever is missing and returns the name of the model. Safe to run again at any time."""
    model, home = settings().ollama_model, _Ollama(settings().ollama_url, say)
    if not home.version():
        home.start()
    try:
        home.fetch(model)
        home.test(model)
    except _TooOld as old:
        home.update(model, str(old))
        try:
            home.fetch(model)
            home.test(model)
        except _TooOld as still:
            raise VisionError(
                f"Ollama {home.version()} cannot run {model} ({still}). Choose another model with OLLAMA_MODEL in .env."
            ) from None
    return model


class _Ollama:
    def __init__(self, url: str, say: Callable[[str], None]):
        self.url, self.say, self.said = url, say, ""
        self.here = urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")
        self.port = urlsplit(url).port or 11434
        self.patience = 60.0  # seconds until a fresh Ollama has to answer

    def tell(self, text: str) -> None:
        if text != self.said:
            self.said = text
            self.say(text)

    def version(self) -> str:
        try:
            return httpx.get(f"{self.url}/api/version", timeout=3).json()["version"]
        except (httpx.HTTPError, ValueError, KeyError):
            return ""

    # ---- the model ------------------------------------------------------------------------------

    def fetch(self, model: str) -> None:
        try:
            names = {m["name"] for m in httpx.get(f"{self.url}/api/tags", timeout=10).json()["models"]}
            if model in names or f"{model}:latest" in names:
                return
            self.tell(f"Asking for {model}")
            wait = httpx.Timeout(30, read=900)
            with httpx.stream("POST", f"{self.url}/api/pull", json={"model": model}, timeout=wait) as answer:
                for line in filter(str.strip, answer.iter_lines()):
                    step = json.loads(line)
                    if "error" in step:
                        if "newer version" in step["error"]:
                            raise _TooOld("the model asks for a newer version")
                        raise VisionError(f"{model} could not be downloaded: {step['error'].strip()}")
                    if step.get("total", 0) > 50e6:
                        done, total = step.get("completed", 0) / 1e9, step["total"] / 1e9
                        self.tell(f"Downloading {model}, {done:.1f} of {total:.1f} GB")
        except httpx.HTTPError as bad:
            raise VisionError(f"The download of {model} stopped ({bad}). Try again, it goes on from there.") from None

    def test(self, model: str) -> None:
        self.tell("Showing the model a test picture")
        try:
            answer = httpx.post(
                f"{self.url}/api/chat",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": QUESTION, "images": [_picture()]}],
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 200},
                },
                timeout=300,
            ).json()
        except httpx.TimeoutException:
            raise _TooOld("it did not answer within five minutes") from None
        except (httpx.HTTPError, ValueError) as bad:
            raise _TooOld(f"it stopped: {bad}") from None
        if "error" in answer:
            raise _TooOld(answer["error"].strip().split(",")[0])
        said = answer["message"].get("content") or answer["message"].get("thinking") or ""
        if "red" not in said.lower():
            raise VisionError(
                f"{model} answers, but it did not see the test picture. It said: {said.strip()[:80] or 'nothing'}. "
                "Choose another model with OLLAMA_MODEL in .env."
            )

    # ---- the program that runs it ---------------------------------------------------------------

    def start(self) -> None:
        if not self.here:
            raise VisionError(f"Nothing answers at {self.url}")
        brew = _brew()
        if brew and _has_ollama(brew):
            self.tell("Starting Ollama")
            _run(brew, "services", "run", "ollama")
        elif own := shutil.which("ollama"):
            self.tell("Starting Ollama")
            quiet = subprocess.DEVNULL
            subprocess.Popen([own, "serve"], stdin=quiet, stdout=quiet, stderr=quiet, start_new_session=True)
        elif brew:
            self.tell("Installing Ollama with Homebrew. This takes a few minutes")
            self._brewed(_run(brew, "install", "ollama", patience=1800))
            _run(brew, "services", "run", "ollama")
        else:
            raise VisionError(f"Ollama is not installed. {BY_HAND}")
        self._wait()

    def update(self, model: str, trouble: str) -> None:
        before, brew = self.version(), _brew()
        if not (self.here and brew and _has_ollama(brew)):
            raise VisionError(
                f"This Ollama ({before or 'unknown version'}) is too old for {model}: {trouble}. {BY_HAND}"
            )
        self.tell(f"Updating Ollama {before} with Homebrew. This takes a few minutes".replace("  ", " "))
        self._brewed(_run(brew, "upgrade", "ollama", patience=1800))
        self.tell("Starting the new Ollama")
        services = _run(brew, "services", "list").stdout.splitlines()
        if any(line.split()[:2] == ["ollama", "started"] for line in services):
            _run(brew, "services", "restart", "ollama")
        else:
            self._stop()
            _run(brew, "services", "run", "ollama")  # runs it now, but does not add it to what starts at login
        self._wait()
        if self.version() == before:
            raise VisionError(
                f"Ollama {before} cannot run {model}: {trouble}. "
                f"Homebrew has {_run(brew, 'list', '--versions', 'ollama').stdout.strip() or 'nothing newer'}. "
                "If that is newer, an old Ollama is still running: stop it, then try again."
            )

    def _brewed(self, done: subprocess.CompletedProcess) -> None:
        if done.returncode:
            lines = [line for line in (done.stderr or done.stdout).splitlines() if line.strip()]
            raise VisionError(f"Homebrew could not do it: {' '.join(lines[-2:]) or 'it gave no reason'}")

    def _stop(self) -> None:
        for pid in _run("lsof", "-ti", f"tcp:{self.port}", "-sTCP:LISTEN").stdout.split():
            if "ollama" in _run("ps", "-o", "comm=", "-p", pid).stdout.lower():  # and nothing else
                os.kill(int(pid), signal.SIGTERM)
        until = time.monotonic() + 15
        while self.version() and time.monotonic() < until:
            time.sleep(0.3)

    def _wait(self) -> None:
        until = time.monotonic() + self.patience
        while not self.version():
            if time.monotonic() > until:
                raise VisionError("Ollama does not start. Start it by hand with: ollama serve")
            time.sleep(0.5)


def _brew() -> str | None:
    places = [shutil.which("brew"), "/opt/homebrew/bin/brew", "/usr/local/bin/brew"]
    return next((p for p in places if p and Path(p).is_file()), None)


def _has_ollama(brew: str) -> bool:
    return _run(brew, "list", "--versions", "ollama").returncode == 0


def _run(*command: str, patience: float = 120) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=patience,
            check=False,
            env={**os.environ, "NONINTERACTIVE": "1", "HOMEBREW_NO_ASK": "1"},
        )
    except FileNotFoundError:
        return subprocess.CompletedProcess(command, 127, "", f"{command[0]} is missing")
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            command, 124, "", f"{command[0]} took longer than {patience / 60:.0f} minutes"
        )


def _picture() -> str:
    """A red circle on blue."""
    picture = np.full((360, 640, 3), (190, 90, 30), np.uint8)
    cv2.circle(picture, (320, 180), 110, (30, 30, 220), -1, cv2.LINE_AA)
    return base64.b64encode(cv2.imencode(".jpg", picture)[1].tobytes()).decode()
