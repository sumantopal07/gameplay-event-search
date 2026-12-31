"""How often we look, and that nothing is lost when a long recording is read in parts."""

from gameplay_search.screen import FAST, Run, Watcher, fill, join, settle_brightness


def watch(shown, seconds, start=0.0):
    looked = []

    def read(value):
        looked.append(value)
        return value

    w = Watcher("word", read, "")
    for n in range(int(seconds * FAST)):
        t = start + n / FAST
        w.see(t, next((v for a, b, v in shown if a <= t < b), ""))
    return w, len(looked)


def test_one_look_a_second_when_nothing_happens():
    _, looks = watch([], 60)
    assert looks <= 61


def test_five_looks_a_second_when_something_does():
    quiet, _ = 40, None
    _, looks = watch([(20, 30, "busted")], 60)
    assert 10 * FAST + quiet <= looks <= 13 * FAST + 5 + 60


def test_the_first_moment_is_not_missed():
    for tenths in range(100, 120, 2):
        start = tenths / 10
        w, _ = watch([(start, start + 4, "wasted")], 30)
        (run,) = w.runs()
        assert run.value == "wasted" and abs(run.start - start) < 0.21 and abs(run.end - (start + 4)) < 0.41


def test_parts_joined_again_equal_the_whole():
    shown = [(55, 64, "busted"), (70, 71.4, "wasted"), (119, 121, "busted")]
    whole = watch(shown, 180)[0].runs()
    parts = []
    for starts, own, ends in ((0, 0, 60), (50, 60, 120), (110, 120, 180)):
        w, _ = watch(shown, ends - starts, starts)
        parts.append([Run(r.kind, r.value, r.start, r.end, r.looks) for r in w.runs(own)])
    joined = join(parts)
    assert [(r.value, r.start) for r in joined] == [(r.value, r.start) for r in whole]
    assert all(abs(a.end - b.end) < 0.01 and a.looks == b.looks for a, b in zip(joined, whole))


def test_stars_that_changed_in_between_are_not_joined():
    parts = [
        [Run("stars", "2 white", 0, 10, 50), Run("stars", "0", 10.2, 10.6, 3)],
        [Run("stars", "2 white", 10.8, 20, 46)],
    ]
    assert [r.value for r in join(parts)] == ["2 white", "0", "2 white"]


def test_single_misreadings_move_nothing():
    from random import Random

    random = Random(4)

    def star(t):
        true = "0" if t < 12 or t > 41 else "2 white" if t < 25 else "3 white"
        return random.choice(["0", "1 grey"]) if random.random() < 0.08 else true

    w = Watcher("stars", star, "0")
    for n in range(60 * FAST):
        w.see(n / FAST, n / FAST)
    long = [(r.value, r.start, r.end) for r in w.runs() if r.looks >= 8]
    assert [v for v, *_ in long if v != "0"] == ["2 white", "3 white"]
    assert abs(next(a for v, a, _ in long if v == "2 white") - 12) <= 0.4
    assert abs(next(a for v, a, _ in long if v == "3 white") - 25) <= 0.4


def test_a_word_that_was_missed_twice_is_still_one_word():
    seen = [(0.0, ""), (0.2, "busted"), (0.4, ""), (0.6, ""), (0.8, "busted"), (1.0, ""), (2.6, "busted")]
    assert [v for _, v in fill(seen)] == ["", "busted", "busted", "busted", "busted", "", "busted"]


def test_brightness_is_settled_by_the_rest_of_the_recording():
    def runs(*values):
        return [Run("stars", v, 10.0 * i, 10.0 * i + 9.8, 50) for i, v in enumerate(values)]

    def colours(*values):
        return [r.value for r in settle_brightness(runs(*values))]

    assert colours("1 between", "0", "2 white") == ["1 grey", "0", "2 white"]  # a bright recording
    assert colours("1 grey", "0", "2 between") == ["1 grey", "0", "2 white"]  # a dark one
    assert colours("1 between", "0") == ["1 grey", "0"]


def test_a_blinking_grey_star_is_never_white():
    """While the police search, the star goes up and down in brightness. Without white stars to compare, too."""
    steady = [Run("stars", "1 between", 0.0, 20.0, 100)]
    blinks = [Run("stars", ["1 grey", "1 between"][i % 2], 20.2 + i * 0.6, 20.6 + i * 0.6, 3) for i in range(60)]
    assert {r.value for r in settle_brightness(steady + blinks)} == {"1 grey"}
    steady = [Run("stars", "1 grey", 0.0, 20.0, 100)]
    assert {r.value for r in settle_brightness(steady + blinks)} == {"1 grey"}


def test_pieces_that_turn_out_equal_become_one():
    pieces = [
        Run("stars", "2 white", 0.0, 5.0, 26),
        Run("stars", "2 between", 5.2, 5.4, 2),
        Run("stars", "2 grey", 5.6, 9.0, 18),
    ]
    assert [(r.value, r.start, r.end, r.looks) for r in settle_brightness(pieces)] == [
        ("2 white", 0.0, 5.0, 26),
        ("2 grey", 5.2, 9.0, 20),
    ]
