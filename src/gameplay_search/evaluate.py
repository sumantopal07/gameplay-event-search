"""Scores the project against an answer key, and keeps every score so changes can be compared.

Events    found, missed and invented, per event, each within its own time tolerance.
Searches  is the right clip in the top five, and are impossible searches refused?
"""

from __future__ import annotations

import json
import tomllib
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from psycopg.types.json import Jsonb

from .indexer import clock
from .profile import Profile
from .rules import Event
from .vision import Eyes

TARGETS = {"screen": 0.90, "video": 0.60, "ordered": 0.70, "refused": 0.80}


@dataclass
class Score:
    right: int = 0
    missed: int = 0
    invented: int = 0

    @property
    def precision(self) -> float:
        return self.right / (self.right + self.invented) if self.right + self.invented else 1.0

    @property
    def recall(self) -> float:
        return self.right / (self.right + self.missed) if self.right + self.missed else 1.0

    @property
    def f1(self) -> float:
        total = 2 * self.right + self.missed + self.invented
        return 2 * self.right / total if total else 1.0

    def __add__(self, other: Score) -> Score:
        return Score(self.right + other.right, self.missed + other.missed, self.invented + other.invented)


def pair(true: list[float], found: list[float], within: float) -> list[tuple[int, int]]:
    """Matches each true moment with at most one found moment. Earliest first gives the most pairs."""
    out, j = [], 0
    truth, seen = sorted(range(len(true)), key=true.__getitem__), sorted(range(len(found)), key=found.__getitem__)
    for i in truth:
        while j < len(seen) and found[seen[j]] < true[i] - within - 1e-9:
            j += 1
        if j < len(seen) and found[seen[j]] <= true[i] + within + 1e-9:
            out.append((i, seen[j]))
            j += 1
    return out


@dataclass
class Report:
    events: dict[str, Score]
    groups: dict[str, Score]
    mistakes: list[dict] = field(default_factory=list)


def score_events(
    db, profile: Profile, recordings: list[int], truth: dict[int, list[dict]], *, sure_only: bool = True
) -> Report:
    per_event: dict[str, Score] = defaultdict(Score)
    mistakes: list[dict] = []
    for rec in recordings:
        rows = db.execute("select * from events where recording_id = %s order by starts", [rec]).fetchall()
        windows = db.execute("select * from windows where recording_id = %s", [rec]).fetchall()
        rows = [r for r in rows if r["confidence"] >= 0.6 or not sure_only]
        for name, kind in profile.events.items():
            wanted = [t for t in truth.get(rec, []) if t["name"] == name]
            got = [r for r in rows if r["name"] == name]
            if not wanted and not got:
                continue
            pairs = pair([t["start"] for t in wanted], [r["starts"] for r in got], kind.within)
            hit, used = {i for i, _ in pairs}, {j for _, j in pairs}
            per_event[name] += Score(len(pairs), len(wanted) - len(pairs), len(got) - len(pairs))
            for i, t in enumerate(wanted):
                if i not in hit:
                    mistakes.append(
                        {
                            "recording": rec,
                            "event": name,
                            "at": t["start"],
                            "kind": "missed",
                            "cause": _why_missed(t, kind, windows, rows),
                        }
                    )
            for j, r in enumerate(got):
                if j not in used:
                    near = min((abs(t["start"] - r["starts"]) for t in wanted), default=None)
                    late = near is not None and near <= 4 * kind.within
                    mistakes.append(
                        {
                            "recording": rec,
                            "event": name,
                            "at": r["starts"],
                            "kind": "invented",
                            "cause": f"right event, {near:.1f} s off" if late else "nothing like it happened then",
                        }
                    )
    groups: dict[str, Score] = defaultdict(Score)
    for name, score in per_event.items():
        if not profile.events[name].not_readable:
            groups["video" if profile.events[name].source == "video" else "screen"] += score
    return Report(dict(per_event), dict(groups), mistakes)


def _why_missed(t: dict, kind, windows: list[dict], rows: list[dict]) -> str:
    """The step where a missed event got lost. This is the list to work from when improving things."""
    if kind.not_readable:
        return "the game does not show it"
    if kind.source != "video":
        return "not read off the screen"
    around = [w for w in windows if w["starts"] - 0.5 <= t["start"] <= w["ends"] + 0.5]
    if not around:
        return "nothing pointed at it"
    if not any(w["chosen"] for w in around):
        return "skipped: the close-look budget was spent on stronger signs"
    answered = [w for w in around if w["answer"]]
    if not answered:
        return "no video model looked at it"
    other = {e["type"] for w in answered for e in w["answer"]["events"]}
    if kind.name in other:
        return "seen, but unsure or at the wrong time"
    return f"the video model called it {', '.join(sorted(other))}" if other else "the video model saw nothing"


# ---- searches ---------------------------------------------------------------------------------


@dataclass
class Question:
    """A search with a known answer. No answer = this never happened, and saying so is the right reply."""

    say: str
    answers: list[dict] = field(default_factory=list)  # {recording: title, start, end}
    group: str = "single"  # single, ordered, words or none

    @property
    def possible(self) -> bool:
        return bool(self.answers)


def load_questions(path: str | Path) -> list[Question]:
    path = Path(path)
    raw = tomllib.loads(path.read_text("utf8")) if path.suffix == ".toml" else json.loads(path.read_text("utf8"))
    out = []
    for q in raw["search"] if isinstance(raw, dict) else raw:
        answers = q.get("answers", [])
        group = q.get("group") or (
            "none"
            if not answers
            else "ordered"
            if any(w in q["say"].lower() for w in ("then", "after", "before", "while", "during", "ended"))
            else "single"
        )
        out.append(Question(q["say"], answers, group))
    return out


def score_searches(searcher, questions: list[Question], *, top: int = 5) -> dict:
    """The right clip is in the top five when it shares at least half of either clip's length."""
    titles = {r["title"]: r["id"] for r in searcher.db.execute("select id, title from recordings").fetchall()}
    groups: dict[str, list[bool]] = defaultdict(list)
    wrong, seconds, refused_right, refused_all = [], [], 0, 0
    for q in questions:
        answer = searcher.find_and_check(q.say, top)
        seconds.append(answer.seconds)
        sure = [r for r in answer.results if r.state != "possible"] if not q.possible else answer.results
        refused_all += not sure
        if not q.possible:
            good = not sure
            refused_right += good
        else:
            good = any(_same_moment(r, a, titles) for r in answer.results for a in q.answers)
        groups[q.group].append(good)
        if not good:
            wrong.append(
                {
                    "say": q.say,
                    "expected": q.answers or "no match",
                    "got": [f"{r.title} {clock(r.start)}-{clock(r.end)}" for r in answer.results] or answer.message,
                }
            )
    impossible = len(groups.get("none", []))
    precision = refused_right / refused_all if refused_all else 1.0
    recall = refused_right / impossible if impossible else 1.0
    return {
        "groups": {k: {"right": sum(v), "of": len(v)} for k, v in groups.items()},
        "rejection_f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
        "seconds": round(sum(seconds) / max(1, len(seconds)), 2),
        "wrong": wrong,
    }


def _same_moment(result, answer: dict, titles: dict) -> bool:
    if "recording" in answer and titles.get(answer["recording"]) != result.recording:
        return False
    both = min(result.end, answer["end"]) - max(result.start, answer["start"])
    return both > 0 and both >= 0.5 * min(result.end - result.start, answer["end"] - answer["start"])


# ---- history ----------------------------------------------------------------------------------


def remember(db, kind: str, scores: dict, profile: Profile, model: str, note: str = "") -> None:
    versions = {"look": Eyes.LOOK_VERSION, "describe": Eyes.SCENE_VERSION, "model": model, "game": profile.name}
    db.execute(
        "insert into eval_runs (kind, note, versions, scores) values (%s, %s, %s, %s)",
        [kind, note, Jsonb(versions), Jsonb(scores)],
    )


def as_scores(report: Report) -> dict:
    def flat(s: Score) -> dict:
        return {**asdict(s), "precision": round(s.precision, 3), "recall": round(s.recall, 3), "f1": round(s.f1, 3)}

    causes: dict[str, int] = defaultdict(int)
    for m in report.mistakes:
        causes[f"{m['kind']}: {m['cause']}"] += 1
    return {
        "events": {k: flat(v) for k, v in report.events.items()},
        "groups": {k: flat(v) for k, v in report.groups.items()},
        "causes": dict(sorted(causes.items(), key=lambda c: -c[1])),
    }


def import_labels(db, recording: int, path: str | Path, profile: Profile, who: str = "file") -> int:
    rows = json.loads(Path(path).read_text("utf8"))
    unknown = {r["name"] for r in rows} - set(profile.events)
    if unknown:
        raise ValueError(f"These are not events: {', '.join(sorted(unknown))}")
    with db.transaction():
        db.execute("delete from labels where recording_id = %s and labeller = %s", [recording, who])
        for r in rows:
            db.execute(
                "insert into labels (recording_id, name, starts, ends, labeller) values (%s, %s, %s, %s, %s)",
                [recording, r["name"], r["start"], r.get("end", r["start"]), who],
            )
    return len(rows)


def labels(db, recordings: list[int]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = defaultdict(list)
    for r in db.execute("select * from labels where recording_id = any(%s) order by starts", [recordings]).fetchall():
        out[r["recording_id"]].append({"name": r["name"], "start": r["starts"], "end": r["ends"], "who": r["labeller"]})
    return out


def agreement(first: list[dict], second: list[dict], profile: Profile) -> float:
    """How often two people (or the same person twice) agree. If they don't, no program can score higher."""
    total = Score()
    for name, kind in profile.events.items():
        a, b = [t["start"] for t in first if t["name"] == name], [t["start"] for t in second if t["name"] == name]
        n = len(pair(a, b, kind.within))
        total += Score(n, len(a) - n, len(b) - n)
    return total.f1


def events_as_labels(events: list[Event]) -> list[dict]:
    return [{"name": e.name, "start": e.start, "end": e.end} for e in events]
