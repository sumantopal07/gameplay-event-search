"""How well do the events survive when the reader makes mistakes?

Hundreds of made-up wanted levels, with looks that are missed or wrong at random. Run this file directly to
see a table: python -m tests.test_misreadings
"""

from collections import defaultdict
from random import Random

import pytest

from gameplay_search import rules
from gameplay_search.evaluate import Score, pair
from gameplay_search.profile import load
from gameplay_search.screen import FAST, Watcher

SECONDS = 1800


def session(random: Random):
    """Half an hour of play: what the stars show, what words appear, and what really happened."""
    t, stars, words, truth = random.uniform(5, 30), [], [], []

    def show(seconds, what):
        nonlocal t
        stars.append((t, t + seconds, what))
        t += seconds

    while t < SECONDS - 150:
        count = random.choice([1, 1, 1, 2, 3])
        truth.append(("wanted_start", t))
        if count == 1 and random.random() < 0.6:
            words.append((t, t + 3.5, "crime_reported"))
            truth.append(("crime_reported", t))
            show(random.uniform(2.5, 8), "1 hollow")
        if random.random() < 0.7:
            show(random.uniform(2, 6), f"{count} grey")
        chase = t
        show(random.uniform(8, 45), f"{count} white")
        while count < 6 and random.random() < 0.5:
            count += 1
            truth.append(("wanted_up", t))
            show(random.uniform(8, 45), f"{count} white")
        if t - chase >= 10:
            truth.append(("police_chase", chase))
        if random.random() < 0.6:  # the stars blink, then turn red: escaped
            for _ in range(random.randint(6, 30)):
                show(random.uniform(0.65, 0.8), f"{count} grey")
                t += 1.0 - (stars[-1][1] - stars[-1][0])
            truth += [("wanted_end", t), ("escaped_police", t)]
            show(random.uniform(2, 40), f"{count} red")
        else:
            truth.append(("wanted_end", t))
            t += random.uniform(0.4, 3)
            word = random.choice(["busted", "wasted"])
            words.append((t, t + random.uniform(3, 5), word))
            truth.append((word, t))
            t += 6
        t += random.uniform(25, 120)
    return stars, words, truth


def score(missed: float, wrong: float, sessions: int = 25, seed: int = 7) -> dict[str, Score]:
    profile, random, total = load(), Random(seed), defaultdict(Score)
    for _ in range(sessions):
        stars, words, truth = session(random)

        def star(t, stars=stars):
            value = next((v for a, b, v in stars if a <= t < b), "0")
            if value == "0" or random.random() < missed:
                return "0"
            count, colour = value.split()
            if random.random() < wrong:
                count = str(max(1, int(count) - random.randint(1, 2)))
            if random.random() < wrong:
                colour = random.choice(["white", "grey", "hollow"])
            return f"{count} {colour}"

        def word(t, words=words):
            return "" if random.random() < 2 * missed else next((v for a, b, v in words if a <= t < b), "")

        watchers = [Watcher("stars", star, "0"), Watcher("word", word, "")]
        for n in range(SECONDS * FAST):
            for watcher in watchers:
                watcher.see(n / FAST, n / FAST)
        seen = sorted((r for w in watchers for r in w.runs()), key=lambda r: (r.start, r.kind))
        events = [e for e in rules.find_events(seen, [], profile.rules) if e.sure]
        for name in {n for n, _ in truth} | {e.name for e in events}:
            true, found = [t for n, t in truth if n == name], [e.start for e in events if e.name == name]
            hits = len(pair(true, found, profile.events[name].within))
            total[name] += Score(hits, len(true) - hits, len(found) - hits)
    return total


@pytest.mark.parametrize("missed, wrong, at_least", [(0, 0, 1.0), (0.05, 0.01, 0.98), (0.10, 0.02, 0.97)])
def test_events_survive_misreadings(missed, wrong, at_least):
    assert sum(score(missed, wrong, sessions=6).values(), Score()).f1 >= at_least


if __name__ == "__main__":
    for missed, wrong in ((0, 0), (0.01, 0.002), (0.05, 0.01), (0.10, 0.02), (0.20, 0.05)):
        result = score(missed, wrong)
        print(f"{missed:4.0%} missed, {wrong:4.1%} wrong: F1 {sum(result.values(), Score()).f1:.3f}")
