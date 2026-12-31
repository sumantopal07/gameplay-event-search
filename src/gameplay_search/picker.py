"""The normal window for choosing files. A web page is never told where a file is, so the program asks for it itself."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
from pathlib import Path

from .media import MediaError

MAC = """
on run argv
  set startFolder to item 1 of argv
  try
    activate
  end try
  with timeout of 900 seconds
    if startFolder is "" then
      set theFiles to choose file with prompt "Choose one or more recordings" with multiple selections allowed
    else
      set theFiles to choose file with prompt "Choose one or more recordings" default location (POSIX file startFolder as alias) with multiple selections allowed
    end if
  end timeout
  set theText to ""
  repeat with aFile in theFiles
    set theText to theText & POSIX path of aFile & linefeed
  end repeat
  return theText
end run
"""
CANCELLED = "-128"  # what macOS answers when somebody presses Cancel
PATIENCE = 900  # seconds that the window may stay open

_window = threading.Lock()


def available() -> bool:
    return sys.platform == "darwin" and shutil.which("osascript") is not None


def ps5_folder(drives: Path = Path("/Volumes")) -> str:
    """Where a PS5 puts recordings on a pen drive, if one is plugged in. The game with the newest file wins."""
    games = [g for g in drives.glob("*/PS5/CREATE/Video Clips/*") if g.is_dir()]
    return str(max(games, key=lambda g: g.stat().st_mtime)) if games else ""


def choose() -> list[Path]:
    """Opens the window and waits. Empty when nothing was chosen."""
    if not _window.acquire(blocking=False):
        raise MediaError("The window for choosing files is already open. It may be behind the browser.")
    try:
        done = subprocess.run(
            ["osascript", "-e", MAC, ps5_folder()], capture_output=True, text=True, timeout=PATIENCE, check=False
        )
    except subprocess.TimeoutExpired:
        return []
    finally:
        _window.release()
    if done.returncode and CANCELLED not in done.stderr:
        raise MediaError(f"The window for choosing files did not open. Paste a path instead. ({done.stderr.strip()})")
    return [Path(line) for line in done.stdout.splitlines() if line.strip()] if not done.returncode else []
