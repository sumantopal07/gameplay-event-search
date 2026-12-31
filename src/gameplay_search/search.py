"""Finds the moment a sentence describes, or says that it never happened.

find()  answers at once from the saved timeline.
check() then lets the video model look at one result and confirm or reject it.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from psycopg.types.json import Jsonb

from . import media
from .config import settings
from .db import save_calls, vector
from .embed import embedder
from .indexer import clock
from .profile import Profile, load
from .query import FILLER, Link, Plan, Step, from_model, parse
from .vision import Clip, Eyes, VisionError

LONGEST_CLIP = 180.0


@dataclass
class Moment:
    """One candidate for one step."""

    recording: int
    start: float
    end: float
    score: float
    sure: bool
    title: str
    event: str = ""
    proof: list[dict] = field(default_factory=list)
    data: dict = field(default_factory=dict)


@dataclass
class Result:
    recording: int
    title: str
    start: float  # of the clip
    end: float
    score: float
    steps: list[dict]
    state: str = "match"  # match, possible, confirmed or rejected
    why: str = ""


@dataclass
class Answer:
    id: int
    sentence: str
    plan: dict
    results: list[Result]
    message: str
    nearest: Result | None = None
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0
    checked: bool = True  # False = nobody could look for it, which is not the same as "no match"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Chain:
    moments: list[Moment]
    closeness: list[float]

    @property
    def score(self) -> float:
        steps = sum(m.score for m in self.moments) / len(self.moments)
        near = sum(self.closeness) / len(self.closeness) if self.closeness else 1.0
        return round(0.7 * steps + 0.3 * near, 4)


def fits(a: Moment, b: Moment, link: Link, within: float | None = None) -> float | None:
    """How well b follows a (1 = immediately, 0 = at the limit), or None when it does not."""
    limit = link.within if within is None else within
    if link.kind == "during":  # b happens somewhere inside a
        return 1.0 if a.start - 1 <= b.start <= max(a.end, a.start) + 1 else None
    if link.kind == "ends":  # b is how a ended
        gap = abs(b.start - a.end)
        return max(0.0, 1 - gap / limit) if b.start >= a.start and gap <= limit else None
    if link.kind == "when":  # about the same time
        gap = b.start - a.start
        return max(0.0, 1 - abs(gap) / limit) if -5 <= gap <= limit else None
    if link.kind == "near":  # either one may come first
        gap = max(b.start - max(a.start, a.end), a.start - max(b.start, b.end), 0.0)
        return 1 - gap / limit if gap <= limit else None
    if b.start <= a.start:  # the second thing starts after the first
        return None
    gap = max(0.0, b.start - max(a.start, a.end))
    return 1 - gap / limit if gap <= limit else None


def chains(
    steps: list[list[Moment]],
    links: list[Link],
    gaps: dict[int, list[tuple[float, float]]],
    within: float | None = None,
) -> list[_Chain]:
    """The best way to get to every candidate of the last step, going through all steps in order."""
    best = [_Chain([m], []) for m in steps[0]]
    for moments, link in zip(steps[1:], links):
        longer = []
        for b in moments:
            options = []
            for chain in best:
                a = chain.moments[-1]
                if a.recording != b.recording or (a.event == b.event and a.start == b.start):
                    continue
                low, high = min(a.start, b.start), max(a.start, b.start)
                if any(low < y and x < high for x, y in gaps.get(a.recording, [])):
                    continue  # the recording stopped in between
                close = fits(a, b, link, within)
                if close is not None:
                    options.append(_Chain(chain.moments + [b], chain.closeness + [close]))
            if options:
                longer.append(max(options, key=lambda c: c.score))
        best = longer
    return sorted(best, key=lambda c: (-min(m.sure for m in c.moments), -c.score))


class Searcher:
    def __init__(self, db, profile: Profile | None = None, eyes: Eyes | None = None):
        self.db, self.profile, self.eyes = db, profile or load(), eyes
        self.calls: list[dict] = []
        if eyes:
            eyes.log = lambda **call: self.calls.append(call)

    # ---- at once -----------------------------------------------------------------------------

    def find(self, sentence: str, limit: int = 5) -> Answer:
        started = time.monotonic()
        plan = self._understand(sentence)
        notes = list(plan.notes)
        results, nearest, message, checked = [], None, "", False
        titles = {r["id"]: r for r in self.db.execute("select id, title, seconds, gaps from recordings").fetchall()}
        blocked = next(
            (
                self.profile.events[e]
                for s in plan.steps
                for e in s.events
                if self.profile.events[e].not_readable and len(s.events) == 1
            ),
            None,
        )
        if not titles:
            message = "There are no recordings yet."
        elif not plan.steps:
            message = "I could not find anything to look for in that sentence. Say what happened, for example: lost the cops, then crashed."
        elif blocked:
            message = blocked.not_readable
        else:
            steps, links, found = self._candidates(plan, notes)
            if checked := bool(steps):
                gaps = {i: [tuple(g) for g in r["gaps"]] for i, r in titles.items()}
                good = chains(found, links, gaps) if all(found) else []
                good = [c for c in good if not self._was_wrong(c, steps, links, titles)]
                results = self._results(good, steps, links, titles, limit)
                if not results:
                    message, nearest = self._no_match(steps, links, found, gaps, titles)
            else:
                message = notes.pop() if notes else "Nothing in that sentence can be checked."
        answer = Answer(
            0,
            sentence.strip(),
            plan.as_dict(),
            results,
            message,
            nearest,
            notes,
            round(time.monotonic() - started, 3),
            checked,
        )
        answer.id = self.db.execute(
            "insert into searches (sentence, plan, answer, seconds) values (%s, %s, %s, %s) returning id",
            [
                answer.sentence,
                Jsonb(answer.plan),
                Jsonb({"results": [asdict(r) for r in results], "message": message}),
                answer.seconds,
            ],
        ).fetchone()["id"]
        return answer

    def _understand(self, sentence: str) -> Plan:
        plan = parse(sentence, self.profile)
        if self.eyes and plan.steps and not any(s.events for s in plan.steps) and settings().model_reads_queries:
            try:
                better = from_model(sentence, self.eyes.understand(sentence), self.profile)
            except VisionError:
                better = None  # the rules' own plan still works
            save_calls(self.db, None, self.calls)
            return better or plan
        return plan

    def _candidates(self, plan: Plan, notes: list[str]) -> tuple[list[Step], list[Link], list[list[Moment]]]:
        """Candidates for every step. Steps nobody can check are left out, and we say so."""
        looked = self.db.execute(
            "select title, exists (select from scenes s where s.recording_id = r.id and s.kind = 'scene') as yes "
            "from recordings r order by id"
        ).fetchall()
        blind = [r["title"] for r in looked if not r["yes"]]  # no video model has looked at the pictures of these
        described = len(blind) < len(looked)
        steps, links, found = [], [], []
        carried: Link | None = None
        for i, step in enumerate(plan.steps):
            link = plan.links[i - 1] if i else None
            if step.events:
                moments = self._events(step)
                self._same_words(moments, step.words)
                if step.describe and described:
                    self._prefer(moments, step.describe)
            else:
                moments = self._words(step.describe)  # what was seen, and what was said
                if described and blind:
                    notes.append(f"The video model has not looked at these yet: {', '.join(blind)}.")
                elif blind and moments:
                    notes.append(f'"{step.words}" was only looked for in what people say, not in the picture.')
                elif blind:  # never say "no match" about pictures that nobody looked at
                    notes.append(
                        f'"{step.words}" was not checked. Only a video model can see that, and none has looked at '
                        "your recordings yet. You can set one up on the page Recordings."
                    )
                    carried = link or carried
                    continue
            if steps:
                links.append(link if carried is None else Link(link.kind, link.within + carried.within))
            carried = None
            steps.append(step)
            found.append(moments)
        return steps, links, found

    def _events(self, step: Step) -> list[Moment]:
        rows = self.db.execute(
            "select e.*, (select coalesce(json_agg(json_build_object('source', p.source, 'detail', p.detail, 'at', p.at) "
            "order by p.id), '[]') from event_evidence p where p.event_id = e.id) as proof "
            "from events e where e.name = any(%s) order by e.recording_id, e.starts",
            [step.events],
        ).fetchall()
        out = []
        for r in rows:
            if step.stars and step.stars not in (r["data"].get("level"), r["data"].get("top")):
                continue
            out.append(
                Moment(
                    r["recording_id"],
                    r["starts"],
                    r["ends"],
                    r["confidence"],
                    r["confidence"] >= 0.6,
                    self.profile.events[r["name"]].title,
                    r["name"],
                    r["proof"],
                    r["data"],
                )
            )
        return out

    def _similar(self, words: str) -> list[dict]:
        """Scenes and speech that mean the same, or share the words."""
        tool = embedder()
        rows = self.db.execute(
            "select recording_id, kind, starts, ends, words, 1 - (vec <=> %s) as meaning, "
            "ts_rank_cd(search, websearch_to_tsquery('english', %s), 32) as shared, "
            "search @@ websearch_to_tsquery('english', %s) as has_all "
            "from scenes where embedder = %s",
            [vector(tool.embed([words], question=True)[0]), words, words, tool.name],
        ).fetchall()
        for r in rows:
            meaning = 0.0 if r["meaning"] is None or np.isnan(r["meaning"]) else r["meaning"]
            r["good"] = r["has_all"] or meaning >= tool.enough
            r["score"] = min(1.0, max(0.0, 0.35 + meaning) + (0.25 if r["has_all"] else 0.0))
        return sorted(rows, key=lambda r: -r["score"])

    def _words(self, words: str) -> list[Moment]:
        out: list[Moment] = []
        for r in self._similar(words)[:200]:
            if not r["good"]:
                continue
            if any(
                m.recording == r["recording_id"] and r["starts"] <= m.end + 5 and r["ends"] >= m.start - 5 for m in out
            ):
                continue  # the next half minute of the same scene
            out.append(
                Moment(
                    r["recording_id"],
                    r["starts"],
                    r["ends"],
                    round(r["score"], 3),
                    r["score"] >= 0.75,
                    "Said" if r["kind"] == "speech" else "Scene",
                    "",
                    [
                        {
                            "source": "sound" if r["kind"] == "speech" else "video",
                            "detail": r["words"],
                            "at": r["starts"],
                        }
                    ],
                )
            )
            if len(out) == 50:
                break
        return sorted(out, key=lambda m: (m.recording, m.start))

    def _same_words(self, moments: list[Moment], words: str) -> None:
        """ "Ran into a truck": of all crashes, those in which the video model saw a truck go first."""

        def cut(text: str) -> set[str]:
            return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in FILLER}

        wanted = cut(words)
        shared = [len(wanted & cut(" ".join(p["detail"] for p in m.proof if p["source"] == "video"))) for m in moments]
        for m, count in zip(moments, shared):
            if max(shared):
                m.score *= 0.85 + 0.15 * count / max(shared)

    def _prefer(self, moments: list[Moment], words: str) -> None:
        """ "Crashed near the beach": crashes near a scene with a beach go first, the others stay."""
        scenes = [r for r in self._similar(words) if r["good"]]
        for m in moments:
            near = next(
                (
                    r
                    for r in scenes
                    if r["recording_id"] == m.recording and r["starts"] - 10 <= m.start <= r["ends"] + 10
                ),
                None,
            )
            if near:
                m.score = min(1.0, m.score + 0.15)
                m.proof = m.proof + [{"source": "video", "detail": near["words"], "at": near["starts"]}]
            else:
                m.score *= 0.7

    # ---- results ---------------------------------------------------------------------------------

    def _results(
        self, found: list[_Chain], steps: list[Step], links: list[Link], titles: dict, limit: int
    ) -> list[Result]:
        out: list[Result] = []
        for chain in found:
            result = self._result(chain, steps, links, titles)
            if any(r.recording == result.recording and _shared(r, result) > 0.5 for r in out):
                continue
            out.append(result)
            if len(out) == limit:
                break
        return out

    def _span(self, chain: _Chain, links: list[Link], seconds: float) -> tuple[float, float]:
        """From where to where the clip goes: all steps with their lead-in, at most three minutes.

        "Crashed during a chase" shows the crash, not the whole chase. When it is all too long, the part where one step
        leads to the next one stays: the end of a long chase and the crash behind it.
        """
        inside = {i for i, link in enumerate(links) if link.kind == "during"}  # these only say when to look
        shown = [m for i, m in enumerate(chain.moments) if i not in inside]
        kinds = self.profile.events
        starts = [m.start - (kinds[m.event].before if m.event else 2) for m in shown]
        ends = [m.end + (kinds[m.event].after if m.event else 2) for m in shown]
        start, end = max(0.0, min(starts)), min(seconds, max(ends))
        if end - start > LONGEST_CLIP:
            meet = [min(a.end, b.start) for a, b in zip(shown, shown[1:])] + [min(shown[-1].end, shown[-1].start + 10)]
            low = max(start, min(meet) - (min(m.start for m in shown) - min(starts)))
            high = min(end, max(meet) + (max(ends) - max(m.end for m in shown)))
            start = max(start, high - LONGEST_CLIP) if high - low <= LONGEST_CLIP else low
            end = min(end, start + LONGEST_CLIP)
        return round(start, 2), round(end, 2)

    def _result(self, chain: _Chain, steps: list[Step], links: list[Link], titles: dict) -> Result:
        info = titles[chain.moments[0].recording]
        start, end = self._span(chain, links, info["seconds"])
        shown = [
            {
                "words": s.words,
                "event": m.event,
                "title": m.title,
                "start": m.start,
                "end": m.end,
                "at": clock(m.start),
                "sure": m.sure,
                "score": round(m.score, 3),
                "proof": m.proof,
                "data": m.data,
            }
            for s, m in zip(steps, chain.moments)
        ]
        result = Result(info["id"], info["title"], start, end, chain.score, shown)
        if not all(m.sure for m in chain.moments):
            result.state = "possible"
        elif not self._unproven(result):
            result.state, result.why = "confirmed", "Read off the screen."
        return result

    def _unproven(self, result: Result) -> list[dict]:
        """Steps that nothing on the screen confirms: only a video model can check those."""
        return [s for s in result.steps if not s["event"] or self.profile.events[s["event"]].source == "video"]

    def _no_match(self, steps, links, found, gaps, titles) -> tuple[str, Result | None]:
        """Says which part was missing, and shows the closest thing there is."""
        names = [self._name(s) for s in steps]
        for moments, name in zip(found, names):
            if not moments:
                others = [n for n, m in zip(names, found) if m]
                rest = f" There is {' and '.join(others)}, but not together with that." if others else ""
                return f"No match. There is no {name} in any recording.{rest}", None
        for i in range(2, len(steps) + 1):  # the first pair of steps that never fits
            if chains(found[:i], links[: i - 1], gaps):
                continue
            link, a, b = links[i - 2], names[i - 2], names[i - 1]
            if link.kind in ("after", "when", "near"):
                close = chains(found[i - 2 : i], [link], gaps, within=1800)
                if close:

                    def apart(c: _Chain) -> float:
                        first, second = c.moments
                        return max(
                            second.start - max(first.start, first.end), first.start - max(second.start, second.end)
                        )

                    c = min(close, key=apart)
                    order = "after" if c.moments[1].start >= c.moments[0].start else "before"
                    return (
                        f"No match. The closest {b} came {_length(apart(c))} {order} {a}; I looked within {_length(link.within)}.",
                        self._result(c, steps[i - 2 : i], [link], titles),
                    )
                return f"No match. There is {a} and {b}, but never {b} after {a} in the same recording.", None
            word = "during" if link.kind == "during" else "at the end of"
            return f"No match. There is {a} and {b}, but no {b} {word} {a}.", None
        return "No match. You marked the only clips that fit as wrong.", None

    def _name(self, step: Step) -> str:
        if not step.events:
            return f'"{step.describe}"'
        title = " or ".join(self.profile.events[e].title.lower() for e in step.events[:2])
        return f'"{title}"' + (f" with {step.stars} stars" if step.stars else "")

    # ---- corrections --------------------------------------------------------------------------------

    def verdict(self, sentence: str, result: dict, right: bool) -> None:
        """Remembers a "right" or "wrong" click. Right ones also become labels for scoring."""
        names = " > ".join(s["event"] or f'"{s["words"]}"' for s in result["steps"])
        with self.db.transaction():
            self.db.execute(
                "delete from verdicts where recording_id = %s and events = %s and starts = %s and ends = %s",
                [result["recording"], names, result["start"], result["end"]],
            )
            self.db.execute(
                "insert into verdicts (recording_id, sentence, events, starts, ends, is_right) values (%s, %s, %s, %s, %s, %s)",
                [result["recording"], sentence, names, result["start"], result["end"], right],
            )
            for s in result["steps"]:
                if right and s["event"]:
                    self.db.execute(
                        "insert into labels (recording_id, name, starts, ends, labeller) select %s, %s, %s, %s, 'click' "
                        "where not exists (select from labels where recording_id = %s and name = %s and abs(starts - %s) < 2)",
                        [
                            result["recording"],
                            s["event"],
                            s["start"],
                            s["end"],
                            result["recording"],
                            s["event"],
                            s["start"],
                        ],
                    )

    def _was_wrong(self, chain: _Chain, steps: list[Step], links: list[Link], titles: dict) -> bool:
        if not hasattr(self, "_wrong"):
            self._wrong = self.db.execute("select * from verdicts where not is_right").fetchall()
        names = " > ".join(m.event or f'"{s.words}"' for s, m in zip(steps, chain.moments))
        recording = chain.moments[0].recording
        start, end = self._span(chain, links, titles[recording]["seconds"])
        return any(
            w["recording_id"] == recording
            and w["events"] == names
            and abs(w["starts"] - start) <= 1.5
            and abs(w["ends"] - end) <= 1.5
            for w in self._wrong
        )

    # ---- the second look ---------------------------------------------------------------------------------

    def check(self, sentence: str, result: Result) -> Result:
        """Only steps the screen did not already prove are shown to the video model."""
        asked = self._unproven(result)
        if not asked or self.eyes is None:
            return result
        path = self.db.execute("select path from recordings where id = %s", [result.recording]).fetchone()["path"]
        questions = [
            f'{s["title"]}: {self.profile.events[s["event"]].means} (searched as "{s["words"]}")'
            if s["event"]
            else s["words"]
            for s in asked
        ]
        clip = Clip(Path(path), result.start, min(result.end, result.start + 60), tuple(s["start"] for s in asked))
        try:
            answers = {a.step: a for a in self.eyes.check(clip, sentence, questions).steps}
        except (VisionError, media.MediaError) as bad:
            result.why = f"Not checked: {bad}"
            return result
        finally:
            save_calls(self.db, result.recording, self.calls)
        verdicts = [answers.get(i) for i in range(1, len(asked) + 1)]
        no = next((v for v in verdicts if v and v.happens == "no"), None)
        if no:
            result.state, result.why = "rejected", no.why
        elif all(v and v.happens == "yes" for v in verdicts):
            result.state, result.why = "confirmed", "; ".join(v.why for v in verdicts if v.why)
        else:
            result.state, result.why = "possible", "; ".join(v.why for v in verdicts if v and v.why)
        return result

    def find_and_check(self, sentence: str, limit: int = 5) -> Answer:
        """Both in one go, for the command line and for scoring."""
        started = time.monotonic()
        answer = self.find(sentence, limit)
        for r in answer.results:
            self.check(answer.sentence, r)
        kept = [r for r in answer.results if r.state != "rejected"]
        if answer.results and not kept:
            answer.nearest = answer.results[0]
            answer.message = f"No match. The best {len(answer.results)} clips were checked and thrown out. The closest: {answer.nearest.why}"
        answer.results = sorted(kept, key=lambda r: {"confirmed": 0, "match": 1, "possible": 2}[r.state])
        answer.seconds = round(time.monotonic() - started, 3)
        return answer

    def clip(self, recording: int, start: float, end: float, *, preview: bool = False) -> Path:
        """The clip as an mp4 file. Made once, then reused. A preview is smaller and ready much sooner."""
        end = min(end, start + LONGEST_CLIP)
        row = self.db.execute(
            "select path, title, fingerprint, height, fps from recordings where id = %s", [recording]
        ).fetchone()
        name = "".join(c if c.isalnum() or c in "-_" else "-" for c in row["title"])[:60]
        kind = "-preview" if preview else ""
        out = settings().clips / f"{name}-{row['fingerprint'][:6]}-{start:.1f}-{end:.1f}{kind}.mp4"
        if not out.exists():
            height = min(720 if preview else 1080, row["height"])
            fps = 30 if preview and row["fps"] > 31 else None
            media.cut(row["path"], start, end, out, height=height, fps=fps, quick=preview)
        return out


def _shared(a: Result, b: Result) -> float:
    both = min(a.end, b.end) - max(a.start, b.start)
    return max(0.0, both) / max(0.1, min(a.end - a.start, b.end - b.start))


def _length(seconds: float) -> str:
    if seconds < 100:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min"
