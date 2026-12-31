#!/bin/sh
# Gets everything ready. Safe to run again at any time.
set -e
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "This project needs uv, a small program that installs Python and its packages."
  echo "Install it with:  brew install uv     (or see https://docs.astral.sh/uv)"
  exit 1
fi

if [ "$(uname)" = Darwin ] && [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 15 ]; then
  echo "This project needs macOS 15 or newer. Its database and picture library are not made for older versions."
  exit 1
fi

[ -f .env ] || cp env.example .env
uv sync
uv run gsearch setup

echo
echo "Ready. Try these:"
echo "  uv run gsearch demo                 make a pretend recording, index it and search it"
echo "  uv run gsearch add ~/Movies/x.mp4   index one of your own"
echo "  uv run gsearch web                  open the page"
