"""The window for choosing files, with a pretend osascript."""

import os

import pytest

from gameplay_search import picker
from gameplay_search.media import MediaError


@pytest.fixture
def mac(tmp_path, monkeypatch):
    """Answers like macOS would, and writes down where the window was told to start."""
    home = tmp_path / "bin"
    home.mkdir()

    def answers(out: str = "", error: str = "", code: int = 0):
        (home / "out").write_text(out)
        (home / "error").write_text(error)
        script = home / "osascript"
        script.write_text(
            f'#!/bin/sh\nprintf "%s" "$3" > "{home}/start"\ncat "{home}/out"\ncat "{home}/error" >&2\nexit {code}\n'
        )
        script.chmod(0o755)

    monkeypatch.setenv("PATH", f"{home}:{os.environ['PATH']}")
    monkeypatch.setattr(picker, "ps5_folder", lambda: "/Volumes/Stick/PS5/CREATE/Video Clips/GTA VI")
    answers.start = lambda: (home / "start").read_text()
    return answers


def test_chosen_files(mac):
    mac("/Volumes/Sandisk 64/GTA VI_1.webm\n/Users/me/Movies/Zoë’s run.mp4\n\n")
    assert [str(p) for p in picker.choose()] == [
        "/Volumes/Sandisk 64/GTA VI_1.webm",
        "/Users/me/Movies/Zoë’s run.mp4",
    ]
    assert mac.start().endswith("Video Clips/GTA VI")


def test_cancel_is_not_a_problem(mac):
    mac(error="0:1: execution error: User canceled. (-128)", code=1)
    assert picker.choose() == []


def test_a_window_that_does_not_open_is_explained(mac):
    mac(error="execution error: No user interaction allowed. (-1713)", code=1)
    with pytest.raises(MediaError, match="Paste a path instead.*-1713"):
        picker.choose()
    mac("/a.mp4\n")
    assert len(picker.choose()) == 1  # and the next try works again


def test_only_one_window_at_a_time(mac):
    with picker._window, pytest.raises(MediaError, match="already open"):
        picker.choose()


def test_the_window_starts_where_the_ps5_saved_last(tmp_path):
    assert picker.ps5_folder(tmp_path) == ""
    old = tmp_path / "Stick" / "PS5" / "CREATE" / "Video Clips" / "Astro Bot"
    new = tmp_path / "Stick" / "PS5" / "CREATE" / "Video Clips" / "Grand Theft Auto VI"
    for folder, when in ((new, 2000), (old, 1000)):
        folder.mkdir(parents=True)
        os.utime(folder, (when, when))
    assert picker.ps5_folder(tmp_path) == str(new)
