"""Setting up the free model, with a pretend Ollama and a pretend Homebrew."""

import json
import os
from types import SimpleNamespace

import pytest

from gameplay_search import local_model
from gameplay_search.vision import VisionError

MODEL = "qwen3.5:4b"
OLD = "pull model manifest: 412: The model you are attempting to pull requires a newer version of Ollama."


@pytest.fixture
def mac(tmp_path, monkeypatch, server, settings):
    """A computer whose Ollama gets newer when Homebrew updates and restarts it."""
    it = SimpleNamespace(version="0.13.2", newest="0.40.26", models=set(), installed=True, sees="Red", crash=False)
    it.service, it.pulled, log = "started", 0, tmp_path / "log"
    log.write_text("")
    it.brewed = lambda: log.read_text().splitlines()

    def running() -> str:
        """What answers now: after an update only a restart brings the new one."""
        done = it.brewed()
        if "upgrade ollama" in done and any(x in done for x in ("services restart ollama", "services run ollama")):
            return it.newest
        return it.version

    def answer(path, body):
        new = running() == "0.40.26"
        if path == "/api/version":
            return 200, {"version": running()}
        if path == "/api/tags":
            return 200, {"models": [{"name": m} for m in it.models]}
        if path == "/api/pull":
            if not new:
                return 200, json.dumps({"status": "pulling manifest"}) + "\n" + json.dumps({"error": OLD})
            it.models.add(body["model"])
            steps = [{"status": "pulling", "total": 3_400_000_000, "completed": n * 10**8} for n in (1, 1, 34)]
            return 200, "\n".join(map(json.dumps, [*steps, {"status": "success"}]))
        if it.crash or not new:
            return 500, {"error": "model runner has unexpectedly stopped, this may be due to resource limitations"}
        return 200, {"message": {"content": it.sees}}

    it.server = server(answer)
    settings(OLLAMA_URL=it.server.url, OLLAMA_MODEL=MODEL)
    brew = tmp_path / "brew"

    def shop(listed: bool = True, upgrade: str = "exit 0"):
        brew.write_text(
            f'#!/bin/sh\necho "$*" >> "{log}"\ncase "$*" in\n"list --versions ollama") exit {0 if listed else 1};;\n'
            f'"services list") echo "ollama {it.service} me file";;\n"upgrade ollama") {upgrade};;\nesac\n'
        )
        brew.chmod(0o755)

    it.shop = shop
    shop()
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    return it


def test_an_old_ollama_is_updated_and_the_model_tried(mac):
    told = []
    assert local_model.prepare(told.append) == MODEL
    assert mac.brewed().count("upgrade ollama") == 1 and "services restart ollama" in mac.brewed()
    assert "Downloading qwen3.5:4b, 3.4 of 3.4 GB" in told and len(told) == len(set(told)) + 1  # asked for it twice
    asked = mac.server.asked[-1]["body"]
    assert asked["model"] == MODEL and asked["messages"][0]["images"]


def test_nothing_is_updated_when_everything_works(mac):
    mac.version, mac.models = mac.newest, {MODEL}
    told = []
    local_model.prepare(told.append)
    assert mac.brewed() == [] and told == ["Showing the model a test picture"]


def test_a_model_that_crashes_is_a_reason_to_update(mac):
    mac.models = {MODEL}  # downloaded in some other way, like the one from Hugging Face
    local_model.prepare(lambda _: None)
    assert "upgrade ollama" in mac.brewed()


def test_a_model_that_crashes_on_the_newest_ollama(mac):
    mac.crash = True
    with pytest.raises(VisionError, match="0.40.26 cannot run qwen3.5:4b.*Choose another"):
        local_model.prepare(lambda _: None)
    assert mac.brewed().count("upgrade ollama") == 1  # and it does not go round in circles


def test_a_blind_model_is_not_accepted(mac):
    mac.sees = "I cannot see pictures"
    with pytest.raises(VisionError, match="did not see the test picture"):
        local_model.prepare(lambda _: None)


def test_an_ollama_that_is_not_from_homebrew(mac):
    mac.shop(listed=False)
    with pytest.raises(VisionError, match="too old.*ollama.com/download"):
        local_model.prepare(lambda _: None)
    assert "upgrade ollama" not in mac.brewed()


def test_what_homebrew_complains_about_is_shown(mac):
    mac.shop(upgrade="echo 'Error: no space left' >&2; exit 1")
    with pytest.raises(VisionError, match="no space left"):
        local_model.prepare(lambda _: None)


def test_an_ollama_that_somebody_started_by_hand(mac, monkeypatch):
    """Only the program on Ollama's own port is stopped, and only when it is called ollama."""
    mac.service = "none"
    mac.shop()
    real, stopped = local_model._run, []

    def run(*command, **how):
        if command[0] in ("lsof", "ps"):
            out = "41\n42\n" if command[0] == "lsof" else {"41": "/opt/homebrew/bin/ollama", "42": "nginx"}[command[-1]]
            return SimpleNamespace(stdout=out, stderr="", returncode=0)
        return real(*command, **how)

    monkeypatch.setattr(local_model, "_run", run)
    monkeypatch.setattr(local_model.os, "kill", lambda pid, _: stopped.append(pid))
    monkeypatch.setattr(local_model.time, "sleep", lambda _: None)
    ticks = iter(range(0, 10**6, 5))
    monkeypatch.setattr(local_model.time, "monotonic", lambda: next(ticks))
    local_model.prepare(lambda _: None)
    assert stopped == [41] and "services run ollama" in mac.brewed()


def test_an_address_on_another_computer_is_left_alone(settings):
    settings(OLLAMA_URL="http://192.0.2.1:9", OLLAMA_MODEL=MODEL)
    home = local_model._Ollama("http://192.0.2.1:9", print)
    with pytest.raises(VisionError, match="Nothing answers"):
        home.start()
