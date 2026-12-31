"""The video model: the only part that costs money or a lot of time, and the only part that can guess.

Two models fit behind the same three questions:
  Gemini  - sends the clip itself, sound included. Paid, or free if Google may use the clips.
  Ollama  - runs on this computer. Free and private, sees a handful of still pictures per clip.
Without either, everything read off the screen still works.
"""

from __future__ import annotations

import base64
import json
import tempfile
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from . import media
from .config import Settings
from .profile import Profile

# US dollars per million tokens: (in, out, valid from). https://ai.google.dev/gemini-api/docs/pricing
PRICES = {
    "gemini-3.5-flash-lite": [(0.30, 2.50, date(2026, 1, 1))],
    "gemini-3.8-flash": [(0.75, 3.75, date(2026, 1, 1)), (1.50, 7.50, date(2027, 1, 1))],
}


class VisionError(RuntimeError):
    """The model could not be reached or did not answer in the agreed form."""


class Refused(VisionError):
    """The model does not want to look at this clip. Asking again would only cost money."""


@dataclass(frozen=True)
class Clip:
    path: Path
    start: float
    end: float
    signs: tuple[float, ...] = ()  # when something was heard or the picture jumped

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class Reply:
    data: dict
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0
    seconds: float = 0.0


# ---- the agreed form of every answer -------------------------------------------------------


class SeenEvent(BaseModel):
    type: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    sure: bool
    seen: str = ""


class CloseLook(BaseModel):
    what_happens: str
    events: list[SeenEvent]


class Scene(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str


class Moment(BaseModel):
    type: str
    time: float = Field(ge=0)


class Scenes(BaseModel):
    scenes: list[Scene]
    moments: list[Moment] = []  # where a closer look may be worth it


class Presented(BaseModel):
    what_happens: str
    titles: list[str] = Field(min_length=1)
    description: str
    tags: list[str] = []
    thumbnail: float = Field(ge=0)
    fun: int = Field(ge=1, le=10)


class StepCheck(BaseModel):
    step: int
    happens: Literal["yes", "no", "unclear"]
    why: str = ""


class Check(BaseModel):
    steps: list[StepCheck]


class PlanStep(BaseModel):
    words: str
    events: list[str] = []
    describe: str = ""
    stars: int = Field(default=0, ge=0, le=6)


class PlanLink(BaseModel):
    kind: Literal["after", "during", "ends", "when"]
    within: float = Field(gt=0, le=3600)


class Understood(BaseModel):
    steps: list[PlanStep] = Field(max_length=6)
    links: list[PlanLink] = Field(max_length=5)


def read_json(text: str) -> dict:
    """The JSON in an answer, even when the model wrote something around it."""
    begin, end = text.find("{"), text.rfind("}")
    if begin < 0 or end < begin:
        raise json.JSONDecodeError("there is no JSON in the answer", text[:50], 0)
    return json.loads(text[begin : end + 1])


def _object(**fields) -> dict:
    return {"type": "object", "properties": fields, "required": list(fields)}


def _list(item: dict) -> dict:
    return {"type": "array", "items": item}


TEXT, NUMBER, YES_NO = {"type": "string"}, {"type": "number"}, {"type": "boolean"}


class VideoModel(Protocol):
    name: str
    free: bool

    def ask(self, clip: Clip | None, prompt: str, schema: dict, *, fps: float = 1, detail: str = "low") -> Reply: ...


class Eyes:
    """The questions we ask, whichever model answers them."""

    LOOK_VERSION, SCENE_VERSION = 1, 2  # raise when a question changes, so old answers are redone

    def __init__(self, model: VideoModel, profile: Profile, log=None):
        self.model, self.profile = model, profile
        self.log = log or (lambda **_: None)  # writes every call to the model_calls table

    def _ask(self, stage: str, form: type[BaseModel], clip: Clip | None, prompt: str, schema: dict, **how):
        problem = ""
        for _ in range(2):
            started = time.monotonic()
            try:
                reply = self.model.ask(clip, prompt + problem, schema, **how)
                answer = form.model_validate(reply.data)
                self.log(stage=stage, model=self.model.name, reply=reply, ok=True, error="")
                return answer
            except (ValidationError, json.JSONDecodeError) as bad:
                error = str(bad).splitlines()[0]
                problem = f"\n\nYour last answer did not follow the agreed form ({error}). Answer again in that form."
            except VisionError as bad:
                self.log(
                    stage=stage,
                    model=self.model.name,
                    ok=False,
                    error=str(bad)[:500],
                    reply=Reply({}, seconds=time.monotonic() - started),
                )
                raise
            self.log(
                stage=stage,
                model=self.model.name,
                reply=Reply({}, seconds=time.monotonic() - started),
                ok=False,
                error=error[:500],
            )
        raise VisionError(f"{self.model.name} did not answer in the agreed form: {error}")

    def look_closely(self, clip: Clip) -> CloseLook:
        """What happens here? Five possible events, or none."""
        events = self.profile.visual
        meanings = "\n".join(f"- {e.name}: {e.means}" for e in events)
        prompt = f"""This is {clip.seconds:.0f} seconds of gameplay from {self.profile.title}. The camera follows the player's character.

First say in one or two sentences what happens.
Then list which of these happen in the clip, if any:
{meanings}

- List only what you can see happen in this clip. Many clips contain none of these, and an empty list is a good answer.
- Things that were already so when the clip starts, such as a wreck by the road, do not count.
- start and end are seconds from the beginning of the clip, with one decimal.
- sure is false when it is partly hidden or you are guessing.
- seen says in a few words what you saw."""
        schema = _object(
            what_happens=TEXT,
            events=_list(
                _object(
                    type={"type": "string", "enum": [e.name for e in events]},
                    start=NUMBER,
                    end=NUMBER,
                    sure=YES_NO,
                    seen=TEXT,
                )
            ),
        )
        look = self._ask("look", CloseLook, clip, prompt, schema, fps=5, detail="high")
        known = {e.name for e in events}
        look.events = [e for e in look.events if e.type in known and e.start <= clip.seconds + 0.5]
        return look

    def describe(self, clip: Clip, every: float = 30) -> Scenes:
        """One or two sentences for every half minute, so free text can be searched, and moments worth a close look."""
        count = max(1, round(clip.seconds / every))
        events = self.profile.visual
        meanings = "\n".join(f"- {e.name}: {e.means}" for e in events)
        prompt = f"""This is {clip.seconds:.0f} seconds of gameplay from {self.profile.title}. The camera follows the player's character.

Describe it in {count} stretches of about {every:.0f} seconds each, in order and without holes.
For each stretch write one or two plain sentences: where the player is (for example a beach, a motel, a highway, a swamp or a shop), whether they are on foot or in what kind of vehicle, what they are doing, who else is there, and the weather or time of day.
Say only what can be seen or heard. Do not guess names. start and end are seconds from the beginning of the clip.

Then list in moments every time one of these may have happened. Each will be looked at again closely, so name it even if you are not sure. An empty list is fine:
{meanings}"""
        schema = _object(
            scenes=_list(_object(start=NUMBER, end=NUMBER, text=TEXT)),
            moments=_list(_object(type={"type": "string", "enum": [e.name for e in events]}, time=NUMBER)),
        )
        answer = self._ask("describe", Scenes, clip, prompt, schema, fps=1, detail="low")
        out = []
        for s in answer.scenes:
            start, end = min(s.start, clip.seconds), min(max(s.end, s.start), clip.seconds)
            if s.text.strip() and end - start > 0.5:
                out.append(
                    Scene(start=round(clip.start + start, 2), end=round(clip.start + end, 2), text=s.text.strip())
                )
        known = {e.name for e in events}
        moments = [
            Moment(type=m.type, time=round(clip.start + m.time, 2))
            for m in answer.moments
            if m.type in known and m.time <= clip.seconds
        ]
        return Scenes(scenes=out, moments=moments)

    def check(self, clip: Clip, sentence: str, steps: list[str]) -> Check:
        """Does every step really happen in this clip? One "no" throws the clip out."""
        listed = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        prompt = f"""Someone searched their {self.profile.title} recordings for: "{sentence}"

This {clip.seconds:.0f}-second clip may show it. Check each step on its own, using only what can be seen or heard:
{listed}

Answer "yes" only when the step clearly happens in this clip, "no" when it does not, and "unclear" when you cannot tell. why says in a few words what you saw instead or what confirmed it."""
        schema = _object(
            steps=_list(
                _object(
                    step={"type": "integer"}, happens={"type": "string", "enum": ["yes", "no", "unclear"]}, why=TEXT
                )
            )
        )
        return self._ask("check", Check, clip, prompt, schema, fps=2, detail="low")

    def present(self, clip: Clip, facts: str = "") -> Presented:
        """A title, a description and a thumbnail for YouTube. The person still reads and changes them."""
        prompt = f"""This is a {clip.seconds:.0f}-second clip that someone recorded while playing {self.profile.title}. It will go on their small YouTube channel.{f" {facts}" if facts else ""}

Watch it and write:
- what_happens: one or two plain sentences about what can be seen.
- titles: three different titles of at most 60 characters. Make people curious or make them laugh, like a friend telling the story, in plain words. Say only what really happens in the clip, or a viewer leaves at once. Do not write everything in capitals and do not name the game, it is added later.
- description: two short sentences in the player's own voice ("I"), without hashtags.
- tags: five to eight things people would type to find this.
- thumbnail: the second of the clip that makes the best still picture: the most dramatic or funniest moment, with the main thing large and clear. No menus, no black or blurred picture.
- fun: from 1 to 10, how much a stranger would enjoy this clip. Driving or walking without anything happening is 2."""
        schema = _object(
            what_happens=TEXT,
            titles=_list(TEXT),
            description=TEXT,
            tags=_list(TEXT),
            thumbnail=NUMBER,
            fun={"type": "integer", "minimum": 1, "maximum": 10},
        )
        return self._ask("present", Presented, clip, prompt, schema, fps=2, detail="low")

    def understand(self, sentence: str) -> Understood:
        """For sentences the rules cannot read ("the pigs nabbed me"). Only names from our list can come back."""
        names = "\n".join(
            f"- {e.name}: {e.title}{f', {e.means}' if e.means else ''}" for e in self.profile.events.values()
        )
        prompt = f"""Someone typed what happened in their {self.profile.title} recording: "{sentence}"

Turn it into steps, in the order they happened. These events are known:
{names}

- events holds the names from this list that mean the same as the step. Leave it empty when none does.
- describe holds the other words worth looking for, such as a place or a vehicle. Leave it empty when there are none.
- stars is the number of wanted stars that was mentioned, or 0.
- links says how each step follows the one before it, so there is one link less than there are steps. kind is "after", "during" (inside the step before), "ends" (how the step before ended) or "when" (about the same time). within is the most seconds between them: 20 for "right after", 180 when nothing is said."""
        schema = _object(
            steps=_list(
                _object(
                    words=TEXT,
                    events=_list({"type": "string", "enum": list(self.profile.events)}),
                    describe=TEXT,
                    stars={"type": "integer", "minimum": 0, "maximum": 6},
                )
            ),
            links=_list(_object(kind={"type": "string", "enum": ["after", "during", "ends", "when"]}, within=NUMBER)),
        )
        return self._ask("understand", Understood, None, prompt, schema)


# ---- Gemini ----------------------------------------------------------------------------------


class Gemini:
    free = False

    def __init__(self, key: str, model: str, url: str = "", patience: int = 8):
        """`patience` is how often a busy answer is tried again. Eight times takes up to four minutes."""
        from google import genai
        from google.genai import types

        self.types, self.name = types, model
        self.client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                base_url=url or None,
                api_version="v1beta",
                timeout=180_000,  # the version Google's own examples use
                retry_options=types.HttpRetryOptions(attempts=patience, initial_delay=2, max_delay=60),
            ),
        )

    def ask(self, clip: Clip | None, prompt: str, schema: dict, *, fps: float = 1, detail: str = "low") -> Reply:
        from google.genai import errors

        types, parts = self.types, []
        if clip:
            with tempfile.TemporaryDirectory() as folder:
                height, rate, kbps = (540, 15, 1500) if detail == "high" else (360, 5, 220)
                small = media.cut(
                    clip.path, clip.start, clip.end, Path(folder) / "clip.mp4", height=height, fps=rate, kbps=kbps
                )
                data = small.read_bytes()
            if len(data) > 14_000_000:  # 20 MB is the limit for one request, and base64 adds a third
                raise VisionError(f"The clip is too big to send ({len(data) / 1e6:.0f} MB)")
            parts.append(
                types.Part(
                    inline_data=types.Blob(data=data, mime_type="video/mp4"),
                    video_metadata=types.VideoMetadata(fps=fps),
                    media_processing=types.MediaProcessing.STATIC,
                )
            )
        parts.append(types.Part(text=prompt))
        # Google advises against changing the temperature of these models, so it is left alone.
        config = types.GenerateContentConfig(
            max_output_tokens=16384,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
            response_mime_type="application/json",
            response_json_schema=schema,
            media_resolution=types.MediaResolution[f"MEDIA_RESOLUTION_{detail.upper()}"] if clip else None,
            # It is a game: shooting and explosions are the subject, not something to refuse.
            safety_settings=[
                types.SafetySetting(category=c, threshold="BLOCK_NONE")
                for c in (
                    "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "HARM_CATEGORY_HARASSMENT",
                    "HARM_CATEGORY_HATE_SPEECH",
                    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                )
            ],
        )
        started = time.monotonic()
        try:
            answer = self.client.models.generate_content(
                model=self.name, contents=[types.Content(role="user", parts=parts)], config=config
            )
        except errors.APIError as bad:
            raise VisionError(f"Gemini answered {bad.code}: {bad.message}") from None
        except Exception as bad:  # no network, time-out
            raise VisionError(f"Could not reach Gemini: {type(bad).__name__}") from None
        used = answer.usage_metadata
        tokens_in = (used.prompt_token_count or 0) if used else 0
        tokens_out = ((used.candidates_token_count or 0) + (used.thoughts_token_count or 0)) if used else 0
        if not answer.text:
            reason = str(answer.candidates[0].finish_reason if answer.candidates else "blocked").split(".")[-1]
            kind = VisionError if reason in ("MAX_TOKENS", "OTHER", "None", "STOP") else Refused
            raise kind(f"Gemini gave no answer ({reason.lower().replace('_', ' ')})")
        return Reply(
            read_json(answer.text),
            tokens_in,
            tokens_out,
            price(self.name, tokens_in, tokens_out),
            time.monotonic() - started,
        )


def price(model: str, tokens_in: int, tokens_out: int, on: date | None = None) -> float:
    rows = [r for r in PRICES.get(model, []) if r[2] <= (on or date.today())]
    if not rows:
        return 0.0
    into, out, _ = rows[-1]
    return round((tokens_in * into + tokens_out * out) / 1e6, 6)


# ---- Ollama ----------------------------------------------------------------------------------


class Ollama:
    free = True
    PICTURES = 16  # more would not fit, or take minutes per clip
    ACROSS, DOWN = 2, 2  # pictures on one sheet. Every image costs about 1000 tokens, however small it is

    def __init__(self, url: str, model: str):
        import httpx

        self.name, self.http = model, httpx.Client(base_url=url, timeout=600)

    def ready(self) -> bool:
        try:
            models = self.http.get("/api/tags", timeout=2).json()["models"]
        except Exception:
            return False
        names = {m["name"] for m in models}
        return self.name in names or f"{self.name}:latest" in names

    def pictures(self, clip: Clip, fps: float) -> tuple[list[str], list[float]]:
        """At most 16 stills: half spread over the clip, half close to the bang, because that is where it happens.

        They come as sheets of four, with the time written on each picture.
        """
        every = [round(i / 5, 1) for i in range(int(clip.seconds * 5))]
        count = min(self.PICTURES, max(1, round(clip.seconds * fps)))
        near = sorted(every, key=lambda t: min((abs(t + clip.start - s - 0.4) for s in clip.signs), default=0))
        chosen = set(near[: count // 2]) if clip.signs else set()
        spread = count - len(chosen)
        chosen |= {every[int((i + 0.5) * len(every) / spread)] for i in range(spread)}
        tiles, times = [], []
        for t, frame in media.frames(clip.path, clip.start, clip.end, 5, (640, 360)):
            at = round(t - clip.start, 1)
            if at in chosen:
                tile = frame.copy()
                words, font = f"{at:.1f} s", cv2.FONT_HERSHEY_SIMPLEX
                (wide, high), _ = cv2.getTextSize(words, font, 0.8, 2)
                cv2.rectangle(tile, (0, 0), (wide + 14, high + 16), (0, 0, 0), -1)
                cv2.putText(tile, words, (7, high + 8), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(tile)
                times.append(at)
        sheets, each = [], self.ACROSS * self.DOWN
        for i in range(0, len(tiles), each):
            some = tiles[i : i + each]
            some += [np.zeros_like(some[0])] * (-len(some) % self.ACROSS)
            sheet = np.vstack([np.hstack(some[k : k + self.ACROSS]) for k in range(0, len(some), self.ACROSS)])
            _, data = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
            sheets.append(base64.b64encode(data.tobytes()).decode())
        return sheets, times

    def ask(self, clip: Clip | None, prompt: str, schema: dict, *, fps: float = 1, detail: str = "low") -> Reply:
        message: dict = {"role": "user", "content": prompt}
        if clip:
            message["images"], times = self.pictures(clip, fps)
            message["content"] = (
                f"The clip is shown as {len(times)} pictures on {len(message['images'])} sheets. Read every sheet from "
                "left to right and from top to bottom. The second of the clip is written on each picture: "
                f"{', '.join(map(str, times))}.\n\n{prompt}"
            )
        # Some Ollama versions ignore "format" for some models, so the form is in the question as well.
        message["content"] += f"\n\nAnswer only with JSON in this form:\n{json.dumps(schema)}"
        started = time.monotonic()
        try:
            answer = self.http.post(
                "/api/chat",
                json={
                    "model": self.name,
                    "messages": [message],
                    "format": schema,
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0, "num_ctx": 8192},
                },
            )
            answer.raise_for_status()
            body = answer.json()
        except Exception as bad:
            raise VisionError(f"Ollama did not answer: {bad}") from None
        said = body["message"].get("content") or body["message"].get("thinking") or ""
        return Reply(
            read_json(said),
            body.get("prompt_eval_count", 0),
            body.get("eval_count", 0),
            0.0,
            time.monotonic() - started,
        )


def choose(settings: Settings, *, quick: bool = False) -> VideoModel | None:
    """Gemini when there is a key, otherwise Ollama when it is running, otherwise nothing.

    quick = somebody is waiting for a search, so give up on a busy model sooner.
    """
    wanted = settings.video_model
    if wanted == "none":
        return None
    if wanted == "gemini" or (wanted == "auto" and settings.gemini_key):
        if not settings.gemini_key:
            raise VisionError("VIDEO_MODEL is gemini but there is no GEMINI_API_KEY in .env")
        return Gemini(settings.gemini_key, settings.gemini_model, settings.gemini_url, 3 if quick else 8)
    if wanted not in ("auto", "ollama"):
        raise VisionError(f"VIDEO_MODEL must be auto, gemini, ollama or none, not {wanted}")
    local = Ollama(settings.ollama_url, settings.ollama_model)
    if local.ready():
        return local
    if wanted == "ollama":
        raise VisionError(
            f"Ollama is not running, or {settings.ollama_model} is missing. "
            f"Start Ollama and run: ollama pull {settings.ollama_model}"
        )
    return None
