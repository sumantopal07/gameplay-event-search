"""The gsearch command."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def main(arguments: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.ERROR)
    parser = argparse.ArgumentParser(
        prog="gsearch", description='Type what happened in your GTA 6 recordings and get the clip, or "no match".'
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    commands.add_parser("setup", help="download the sound models and check that everything works")
    p = commands.add_parser("add", help="index recordings (a file, or a folder with files)")
    p.add_argument("files", nargs="+")
    commands.add_parser("list", help="show the recordings")
    p = commands.add_parser("events", help="show what was found in a recording")
    p.add_argument("recording", type=int)
    p = commands.add_parser("find", help="search")
    p.add_argument("sentence", nargs="+")
    p.add_argument("--save", action="store_true", help="also cut the clips")
    p = commands.add_parser("web", help="open the web page")
    p.add_argument("--port", type=int, default=8321)
    p.add_argument("--no-browser", action="store_true")
    p = commands.add_parser("labels", help="load an answer key for a recording")
    p.add_argument("recording", type=int)
    p.add_argument("file")
    p = commands.add_parser("score", help="score events or searches against an answer key")
    p.add_argument("what", choices=["events", "searches", "history"])
    p.add_argument("file", nargs="?", help="for searches: the list of questions and answers")
    p.add_argument("--note", default="", help="what you changed since the last score")
    p.add_argument("--recording", type=int, action="append")
    p = commands.add_parser("post", help="turn the best moments into YouTube posts, and upload the ones you approve")
    posts = p.add_subparsers(dest="what", required=True, metavar="what")
    q = posts.add_parser(
        "suggest", help="find moments worth posting and write a title, a text and a thumbnail for each"
    )
    q.add_argument("recordings", nargs="*", type=int, help="all recordings when left out")
    q.add_argument("--count", type=int, default=5)
    q = posts.add_parser("make", help="write a post for a clip that you choose, for example: make 2 23:29 24:12")
    q.add_argument("recording", type=int)
    q.add_argument("start", type=_seconds)
    q.add_argument("end", type=_seconds)
    posts.add_parser("list", help="show the posts")
    q = posts.add_parser("save", help="save clip, thumbnail and text as files, to upload them by hand")
    q.add_argument("post", type=int)
    q.add_argument("--to", default=".", help="the folder")
    q = posts.add_parser("upload", help="upload one post to your channel, after you say yes")
    q.add_argument("post", type=int)
    q.add_argument("--privacy", choices=["private", "unlisted", "public"], help="private when left out")
    q.add_argument("--yes", action="store_true", help="do not ask again")
    p = commands.add_parser("youtube", help="connect your YouTube channel")
    p.add_argument("what", choices=["connect", "status", "disconnect"])
    p.add_argument("file", nargs="?", help="the first time: the client file from Google Cloud")
    commands.add_parser("model", help="set up the free video model: updates Ollama if needed, downloads it, tries it")
    commands.add_parser("demo", help="make a test recording, index it, score it and search it")
    p = commands.add_parser("remove", help="forget a recording (the video file stays)")
    p.add_argument("recording", type=int)

    options = parser.parse_args(arguments)
    try:
        return COMMANDS[options.command](options) or 0
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue where it was.")
        return 130
    except Exception as bad:
        from . import db, media, setup, vision, youtube

        expected = (db.DatabaseError, media.MediaError, setup.SetupError, vision.VisionError, youtube.YouTubeError)
        if isinstance(bad, (*expected, ValueError, FileNotFoundError)):
            print(f"Error: {bad}", file=sys.stderr)
            return 1
        raise


def _seconds(text: str) -> float:
    """23:29 or 1:02:03.5 or 1409"""
    out = 0.0
    for piece in text.split(":"):
        out = out * 60 + float(piece)
    return out


def _setup(_) -> int:
    from . import setup

    results = setup.doctor()
    for works, what, detail in results:
        print(f"{'ok ' if works else 'NO '} {what:18s} {detail}")
    return 0 if all(works for works, *_ in results) else 1


def _model(_) -> None:
    from . import local_model

    print(f"{local_model.prepare(lambda text: print(f'  {text}', flush=True))} is ready")


def _index(db, files: list[Path], model="auto") -> list[int]:
    from . import media
    from .indexer import Indexer

    indexer, out = Indexer(db, model=model, say=lambda text: print(f"  {text}", flush=True)), []
    if indexer.model is None and model == "auto":
        print(
            "No video model is set up, so crashes, flips, explosions, splashes and shootouts will only be guessed from sound."
        )
    for file in files:
        print(file.name)
        try:
            number = indexer.add(file)
            done = indexer.index(number)
        except media.MediaError as bad:  # one broken file does not stop the others
            print(f"  Problem: {bad}")
            continue
        for note in db.execute("select warnings from recordings where id = %s", [number]).fetchone()["warnings"]:
            print(f"  Note: {note}")
        print(f"  Recording {number}: {done['events']} events, {done['seconds']} s")
        for problem in done["problems"]:
            print(f"  Problem: {problem}")
        out.append(number)
    return out


def _add(options) -> int:
    from . import db, media

    files = [file for name in options.files for file in media.videos(name)]
    with db.connect() as c:
        done = _index(c, files)
    return 0 if len(done) == len(files) else 1


def _list(_) -> None:
    from . import db
    from .indexer import clock

    with db.connect() as c:
        rows = c.execute(
            "select r.*, (select count(*) from events e where e.recording_id = r.id) as n, "
            "(select coalesce(sum(usd), 0) from model_calls m where m.recording_id = r.id) as usd from recordings r order by id"
        ).fetchall()
    for r in rows:
        print(f"{r['id']:4d}  {clock(r['seconds']):>8s}  {r['n']:4d} events  ${r['usd']:.2f}  {r['title']}")
    if not rows:
        print("No recordings yet. Add one with: gsearch add FILE")


def _events(options) -> None:
    from . import db
    from .indexer import clock
    from .profile import load

    profile = load()
    with db.connect() as c:
        rows = c.execute(
            "select e.*, (select detail from event_evidence p where p.event_id = e.id order by id limit 1) as why "
            "from events e where recording_id = %s order by starts",
            [options.recording],
        ).fetchall()
    for r in rows:
        sure = "" if r["confidence"] >= 0.6 else "possible: "
        print(f"{clock(r['starts']):>8s}  {profile.events[r['name']].title:24s} {sure}{r['why']}")
    if not rows:
        print("Nothing was found in that recording.")


def _show(result, number: int | None = None) -> None:
    from .indexer import clock

    label = (
        {"match": "Match", "confirmed": "Confirmed", "possible": "Possible", "rejected": "Closest"}[result.state]
        if number
        else "Closest"
    )
    print(f"{f'{number}. ' if number else ''}{label}: {result.title}, {clock(result.start)} to {clock(result.end)}")
    for s in result.steps:
        print(f"     {s['at']:>7s}  {s['title']}: {s['proof'][0]['detail'] if s['proof'] else ''}")
    if result.why:
        print(f"     {result.why}")


def _find(options) -> None:
    from . import db
    from .config import settings
    from .profile import load
    from .search import Searcher
    from .vision import Eyes, choose

    model, profile = choose(settings(), quick=True), load()
    with db.connect() as c:
        searcher = Searcher(c, profile, Eyes(model, profile) if model else None)
        answer = searcher.find_and_check(" ".join(options.sentence))
        for note in answer.notes:
            print(note)
        for i, r in enumerate(answer.results, 1):
            _show(r, i)
            if options.save:
                print(f"     {searcher.clip(r.recording, r.start, r.end)}")
        if not answer.results:
            print(answer.message)
            if answer.nearest:
                _show(answer.nearest)
        print(f"({answer.seconds:.2f} s)")


def _web(options) -> int | None:
    import socket
    import threading
    import webbrowser

    import uvicorn

    from .web import create

    address = f"http://127.0.0.1:{options.port}"
    with socket.socket() as door:
        if door.connect_ex(("127.0.0.1", options.port)) == 0:
            print(
                f"Something already runs at {address}. If it is this program, stop it in its own window with Ctrl+C "
                "and start it again here. Or use another door: gsearch web --port 8322"
            )
            return 1
    if not options.no_browser:
        threading.Timer(1.5, webbrowser.open, [address]).start()
    print(f"Open {address} (Ctrl+C stops it)")
    uvicorn.run(create(), host="127.0.0.1", port=options.port, log_level="warning")


def _labels(options) -> None:
    from . import db, evaluate
    from .profile import load

    with db.connect() as c:
        print(f"{evaluate.import_labels(c, options.recording, options.file, load())} labels saved")


def _score(options) -> int:
    from . import db, evaluate
    from .config import settings
    from .indexer import clock
    from .profile import load
    from .search import Searcher
    from .vision import Eyes, choose

    profile = load()
    with db.connect() as c:
        if options.what == "history":
            for r in c.execute("select * from eval_runs order by id").fetchall():
                shown = (
                    {k: v["f1"] for k, v in r["scores"]["groups"].items()}
                    if r["kind"] == "events"
                    else {
                        **{k: f"{v['right']}/{v['of']}" for k, v in r["scores"]["groups"].items()},
                        "rejection": r["scores"]["rejection_f1"],
                    }
                )
                print(
                    f"{r['created_at']:%d %b %H:%M}  {r['kind']:9s} {json.dumps(shown)}  {r['versions']['model']}  {r['note']}"
                )
            return 0
        model = choose(settings())
        name = model.name if model else "none"
        if options.what == "searches":
            if not options.file:
                raise ValueError("Give the file with questions, for example: gsearch score searches questions.toml")
            scores = evaluate.score_searches(
                Searcher(c, profile, Eyes(model, profile) if model else None), evaluate.load_questions(options.file)
            )
            for group, s in scores["groups"].items():
                print(f"{group:8s} {s['right']:3d} of {s['of']}")
            print(
                f"Refusing impossible searches (Rejection-F1): {scores['rejection_f1']:.2f}   {scores['seconds']} s per search"
            )
            for w in scores["wrong"]:
                print(
                    f"  wrong: {w['say']}\n     expected {json.dumps(w['expected'])}\n     got      {json.dumps(w['got'])}"
                )
            evaluate.remember(c, "searches", scores, profile, name, options.note)
            return 0
        truth = evaluate.labels(
            c, options.recording or [r["id"] for r in c.execute("select id from recordings").fetchall()]
        )
        if not truth:
            raise ValueError(
                "There are no labels yet. Label a recording on the web page first, or load a file with: gsearch labels"
            )
        report = evaluate.score_events(c, profile, list(truth), truth)
        _print_report(report, profile, name)
        evaluate.remember(c, "events", evaluate.as_scores(report), profile, name, options.note)
        titles = {r["id"]: r["title"] for r in c.execute("select id, title from recordings").fetchall()}
        for m in report.mistakes:
            print(
                f"  {m['kind']}: {profile.events[m['event']].title} at {clock(m['at'])} in {titles[m['recording']]}: {m['cause']}"
            )
    return 0


def _print_report(report, profile, model: str) -> None:
    from .evaluate import TARGETS

    print(f"{'':24s} right missed invented    F1")
    for name, s in report.events.items():
        print(f"{profile.events[name].title:24s} {s.right:5d} {s.missed:6d} {s.invented:8d}  {s.f1:.2f}")
    for group, s in report.groups.items():
        if group == "video" and model == "none":
            print("Crashes, flips, explosions, splashes and shootouts need a video model, and none was used here.")
            continue
        what = "Read off the screen" if group == "screen" else "Seen by the video model"
        print(f"{what:24s} {s.right:5d} {s.missed:6d} {s.invented:8d}  {s.f1:.2f}  (target {TARGETS[group]:.2f})")


def _post(options) -> int:
    from . import db, publish, youtube
    from .config import settings
    from .indexer import clock
    from .profile import load
    from .vision import Eyes, choose

    with db.connect() as c:
        if options.what in ("suggest", "make"):
            model, profile = choose(settings()), load()
            eyes = Eyes(model, profile) if model else None
            if not eyes:
                print("No video model is set up, so the words come from simple rules.")
            if options.what == "make":
                pick = publish.chosen(c, options.recording, options.start, options.end)
                made = [publish.draft(c, options.recording, pick, eyes, profile)]
            else:
                numbers = options.recordings or [r["id"] for r in c.execute("select id from recordings").fetchall()]
                made = publish.suggest(c, numbers, eyes, options.count)
            if not made:
                print("Nothing new that is worth a post. Choose a clip yourself with: gsearch post make")
        rows = c.execute(
            "select p.*, r.title as recording from posts p join recordings r on r.id = p.recording_id "
            "where p.state <> 'dropped' order by p.id"
        ).fetchall()
        if options.what in ("suggest", "make"):
            rows = [r for r in rows if r["id"] in made]
        if options.what in ("suggest", "make", "list"):
            for r in rows:
                where = f"https://youtu.be/{r['video_id']} ({r['privacy']})" if r["video_id"] else r["state"]
                print(f"{r['id']:4d}  {r['title']}")
                print(f"      {clock(r['starts'])} to {clock(r['ends'])} of {r['recording']}, {where}")
                if r["note"]:
                    print(f"      {r['note']}")
            if not rows and options.what == "list":
                print("No posts yet. Make some with: gsearch post suggest")
            return 0
        row = next((r for r in rows if r["id"] == options.post), None)
        if not row:
            raise publish.PostError("There is no such post")
        if options.what == "save":
            for file in publish.save(c, options.post, options.to):
                print(file)
            return 0
        channel = youtube.channel()
        if not channel:
            raise youtube.YouTubeError("No channel is connected yet. Run: gsearch youtube connect")
        row = publish.change(c, options.post, privacy=options.privacy)
        print(f"{row['title']}\n\n{row['description']}\n")
        ask = f"Upload this to {channel['title']} ({channel['handle']}) as {row['privacy']}? (y/n) "
        if not options.yes and input(ask).strip().lower() not in ("y", "yes"):
            print("Nothing was uploaded.")
            return 0
        clip, picture = publish.files(c, options.post)
        done = youtube.upload(c, options.post, clip, picture, print)
        print(done["url"])
        if done["note"]:
            print(done["note"])
    return 0


def _youtube(options) -> None:
    from . import youtube

    if options.what == "connect":
        if options.file:
            youtube.take_client(options.file)
        channel = youtube.connect()
        print(f"Connected to {channel['title']} ({channel['handle']})")
    elif options.what == "disconnect":
        youtube.disconnect()
        print("Disconnected. You can also take the permission back at https://myaccount.google.com/connections")
    else:
        channel = youtube.channel()
        print(f"Connected to {channel['title']} ({channel['handle']})" if channel else "No channel is connected yet.")


def _demo(_) -> int:
    from . import db, demo, evaluate
    from .config import settings
    from .profile import load
    from .search import Searcher

    video = settings().home / "demo" / "demo.mp4"
    if not video.exists():
        print("Drawing a pretend recording, four and a half minutes long. This takes about a minute.")
        demo.make(video)
    profile = load()
    with db.connect() as c:
        number = _index(c, [video], model=None)[0]  # drawn crashes would only confuse a real video model
        evaluate.import_labels(c, number, video.with_suffix(".labels.json"), profile)
        report = evaluate.score_events(c, profile, [number], evaluate.labels(c, [number]))
        print()
        _print_report(report, profile, "none")
        for sentence in (
            "lost the cops, then went up to six stars",
            "busted after a police chase",
            "wasted with six stars",
            "busted right after getting wasted",
            "lost the cops within 30 seconds of a busted",
        ):
            print(f"\n> {sentence}")
            answer = Searcher(c, profile).find_and_check(sentence, 2)
            for i, r in enumerate(answer.results, 1):
                _show(r, i)
            if not answer.results:
                print(answer.message)
    print("\nThe pretend recording tests reading, rules and search. Try your own next: gsearch add FILE")
    return 0


def _remove(options) -> None:
    from . import db

    with db.connect() as c:
        row = c.execute("delete from recordings where id = %s returning title", [options.recording]).fetchone()
        print(f"Forgot {row['title']}. The video file was not touched." if row else "There is no such recording.")


COMMANDS = {
    "setup": _setup,
    "model": _model,
    "add": _add,
    "list": _list,
    "events": _events,
    "find": _find,
    "web": _web,
    "labels": _labels,
    "score": _score,
    "post": _post,
    "youtube": _youtube,
    "demo": _demo,
    "remove": _remove,
}

if __name__ == "__main__":
    sys.exit(main())
