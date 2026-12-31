from gameplay_search.windows import LONGEST, Hint, cutscenes, plan


def hint(at, strength=0.5, kind="any", why="Sudden noise: x"):
    return Hint(at, kind, strength, why)


def test_a_window_starts_before_the_bang():
    (w,) = plan([hint(100)], 3600)
    assert w.start == 96 and 10 <= w.end - w.start <= LONGEST


def test_close_bangs_share_one_window():
    windows = plan([hint(100), hint(103), hint(105)], 3600)
    assert len(windows) == 1 and windows[0].end - windows[0].start <= LONGEST


def test_every_hint_is_inside_a_window_with_room_after_it():
    hints = [hint(t) for t in (3, 100, 104, 109, 113, 118, 140, 141, 3598)]
    windows = plan(hints, 3600, per_hour=3600)
    for h in hints:
        assert any(w.start <= h.at and (h.at + 1.5 <= w.end or w.end == 3600) for w in windows), h
    assert all(0 <= w.start < w.end <= 3600 and w.end - w.start <= LONGEST + 0.01 for w in windows)


def test_the_strongest_win_when_the_budget_is_small():
    hints = [hint(100 * i, 0.2 + i / 100) for i in range(1, 36)]
    chosen = [w for w in plan(hints, 3600, per_hour=200) if w.chosen]
    assert 180 <= sum(w.end - w.start for w in chosen) <= 200
    assert min(w.start for w in chosen) > 1500


def test_a_short_recording_gets_three_minutes():
    chosen = [w for w in plan([hint(15 * i) for i in range(1, 20)], 300) if w.chosen]
    assert 170 <= sum(w.end - w.start for w in chosen) <= 180


def test_all_of_a_chase_is_planned_but_strong_signs_go_first():
    windows = plan([hint(150, 0.4), hint(300, 0.1)], 3600, chases=[(100, 200)], per_hour=0)
    inside = [w for w in windows if w.start < 200]
    assert inside[0].start == 100 and inside[-1].end == 200
    assert all(b.start <= a.end for a, b in zip(inside, inside[1:]))  # no hole
    assert all(3 <= w.end - w.start <= LONGEST for w in windows)
    strongest = sorted(windows, key=lambda w: -w.strength)
    assert strongest[0].hints[0].at == 150 and strongest[-1].hints[0].at == 300


def test_chases_do_not_cross_a_hole_or_the_end():
    windows = plan([], 200, gaps=[(120, 150)], chases=[(100, 260)])
    assert windows and all(w.end <= 120 or w.start >= 150 for w in windows) and max(w.end for w in windows) == 200


def test_two_kinds_of_signs_beat_one():
    one = plan([hint(100, 0.5)], 3600)[0].strength
    same = plan([hint(100, 0.5), hint(101, 0.5)], 3600)[0].strength
    two = plan([hint(100, 0.5), hint(100, 0.5, "crash", "Smash, crash: heard")], 3600)[0].strength
    assert one == same < two


def test_films_count_for_less():
    films = cutscenes([100, 103, 106, 109, 112, 400])
    assert films == [(100, 112)]
    windows = plan([hint(105, 0.6), hint(300, 0.4)], 3600, films=films)
    assert windows[0].strength < windows[1].strength


def test_no_window_crosses_a_hole():
    for w in plan([hint(98), hint(130)], 3600, gaps=[(100, 128)]):
        assert not (w.start < 100 < w.end) and not (w.start < 128 < w.end)
