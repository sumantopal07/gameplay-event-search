"""Settings. Everything can be changed in the .env file; nothing secret is ever printed or logged."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def _env_file() -> dict[str, str]:
    path = (PROJECT if (PROJECT / "pyproject.toml").exists() else Path.cwd()) / ".env"
    values = {}
    if path.exists():
        for line in path.read_text("utf8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip("'\"")
    return values


def _home() -> Path:
    return PROJECT / "data" if (PROJECT / "pyproject.toml").exists() else Path.home() / ".gameplay-search"


@dataclass(frozen=True)
class Settings:
    home: Path  # models, database, clips
    database_url: str  # empty = use the database that comes with the project
    video_model: str  # auto, gemini, ollama or none
    gemini_key: str = field(repr=False)
    gemini_model: str = ""
    gemini_url: str = ""
    ollama_url: str = ""
    ollama_model: str = ""
    embed_model: str = ""  # empty = the small model that "gsearch setup" downloads
    max_usd_per_hour: float = 1.0  # stop paid calls for a recording above this, per hour of footage
    describe_scenes: bool = True
    model_reads_queries: bool = True
    youtube_channel: str = ""  # the @name uploads must go to; empty = whichever channel signs in
    youtube_per_day: int = 3

    @property
    def models(self) -> Path:
        return self.home / "models"

    @property
    def clips(self) -> Path:
        return self.home / "clips"


@cache
def settings() -> Settings:
    file = _env_file()

    def get(name: str, default: str = "") -> str:
        return os.environ.get(name) or file.get(name) or default

    return Settings(
        home=Path(get("GSEARCH_HOME", str(_home()))).expanduser().resolve(),
        database_url=get("DATABASE_URL"),
        video_model=get("VIDEO_MODEL", "auto").lower(),
        gemini_key=get("GEMINI_API_KEY"),
        gemini_model=get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_url=get("GEMINI_URL"),
        ollama_url=get("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
        ollama_model=get("OLLAMA_MODEL", "qwen3-vl:4b"),
        embed_model=get("EMBED_MODEL"),
        max_usd_per_hour=float(get("MAX_USD_PER_HOUR", "1.0")),
        describe_scenes=get("DESCRIBE_SCENES", "yes").lower() in ("yes", "true", "1", "on"),
        model_reads_queries=get("MODEL_READS_QUERIES", "yes").lower() in ("yes", "true", "1", "on"),
        youtube_channel=get("YOUTUBE_CHANNEL"),
        youtube_per_day=int(get("YOUTUBE_PER_DAY", "3")),
    )
