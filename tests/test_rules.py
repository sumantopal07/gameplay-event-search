"""One wanted level at a time: how it starts, goes up and ends."""

from gameplay_search.rules import find_events
from gameplay_search.screen import Run


def runs(*pieces):
    """("2 white", 10, 20) means two white stars from second 10 to 20; ("busted", ...) is a banner."""
    out = [Run("stars" if v[0].isdigit() else "word", v, a, b, max(1, round((b - a) * 5))) for v, a, b in pieces]
    lit = sorted((r for r in out if r.kind == "stars"), key=lambda r: r.start)
    filled, at = [], 0.0
    for r in lit:
        if r.start - at > 0.25:
            filled.append(Run("stars", "0", at, r.start - 0.2, max(1, round((r.start - at) * 5))))
        filled.append(r)
        at = r.end
    filled.append(Run("stars", "0", at + 0.2, at + 100, 500))
    return sorted(filled + [r for r in out if r.kind == "word"], key=lambda r: r.start)


def names(events):
    return [(e.name, round(e.start, 1)) for e in events]


def find(profile, *pieces, gaps=()):
    return find_events(runs(*pieces), list(gaps), profile.rules)


def test_red_stars_mean_an_escape(profile):
    events = find(profile, ("1 grey", 10, 14), ("2 white", 14, 30), ("2 grey", 30, 40), ("2 red", 40, 52))
    assert names(events) == [
        ("wanted_start", 10),
        ("police_chase", 14),
        ("wanted_up", 14),
        ("escaped_police", 40),
        ("wanted_end", 40),
    ]
    assert all(e.sure for e in events)


def test_busted_is_not_an_escape(profile):
    events = find(profile, ("3 white", 10, 30), ("busted", 31, 35))
    assert names(events) == [("police_chase", 10), ("wanted_start", 10), ("wanted_end", 30.2), ("busted", 31)]
    assert next(e for e in events if e.name == "busted").data["level"] == 3


def test_red_just_before_wasted_is_not_an_escape(profile):
    events = find(profile, ("3 white", 10, 30), ("3 red", 30, 32), ("wasted", 34, 38))
    assert "escaped_police" not in dict(names(events))


def test_stars_that_come_back_never_ended(profile):
    events = find(profile, ("1 white", 10, 20), ("1 white", 32, 50), ("1 red", 50, 55))
    assert [n for n, _ in names(events)].count("wanted_start") == 1
    assert ("escaped_police", 50) in names(events)


def test_stars_that_just_disappear_are_only_a_maybe(profile):
    events = find(profile, ("1 white", 10, 25))
    end = next(e for e in events if e.name == "wanted_end")
    assert end.start == 25.2 and not end.sure


def test_the_same_stars_after_a_long_pause_are_not_a_new_wanted_level(profile):
    events = find(profile, ("3 white", 10, 25), ("3 white", 125, 140), ("3 red", 140, 150))
    assert [n for n, _ in names(events)].count("wanted_start") == 1
    assert [t for n, t in names(events) if n == "wanted_end"] == [140]


def test_one_new_star_after_a_long_pause_is_a_new_wanted_level(profile):
    events = find(profile, ("3 white", 10, 25), ("1 grey", 125, 140))
    assert [t for n, t in names(events) if n == "wanted_start"] == [10, 125]


def test_red_seen_later_makes_the_maybe_certain(profile):
    events = find(profile, ("1 white", 10, 25), ("1 red", 60, 70))
    assert next(e for e in events if e.name == "escaped_police").sure


def test_blinking_stars_do_not_restart_the_wanted_level(profile):
    blink = [(f"{2} grey", 20 + k, 20.7 + k) for k in range(12)]
    events = find(profile, ("2 white", 10, 20), *blink, ("2 red", 32, 36))
    assert [n for n, _ in names(events)] == ["police_chase", "wanted_start", "escaped_police", "wanted_end"]


def test_one_wrong_look_changes_nothing(profile):
    events = find(profile, ("2 white", 10, 20), ("5 white", 20, 20.2), ("2 white", 20.2, 30), ("2 red", 30, 33))
    assert "wanted_up" not in dict(names(events))


def test_a_star_that_was_briefly_unreadable_is_not_a_new_star(profile):
    events = find(profile, ("3 white", 10, 20), ("2 white", 20, 22), ("3 white", 22, 30), ("3 red", 30, 33))
    assert "wanted_up" not in dict(names(events))


def test_a_hole_in_the_recording_ends_nothing(profile):
    seen = [Run("stars", "2 white", 10, 20, 50), Run("stars", "0", 59, 160, 500), Run("word", "busted", 60, 64, 20)]
    events = find_events(seen, [(20.1, 59)], profile.rules)
    assert "wanted_end" not in dict(names(events)) and "escaped_police" not in dict(names(events))


def test_the_same_banner_twice_in_a_row_is_one(profile):
    events = find(profile, ("wasted", 10, 13), ("wasted", 13.8, 15), ("wasted", 60, 63))
    assert names(events) == [("wasted", 10), ("wasted", 60)]


def test_a_hollow_star_means_a_reported_crime(profile):
    events = find(profile, ("1 hollow", 10, 16), ("1 white", 16, 40), ("1 red", 40, 44))
    assert ("crime_reported", 10) in names(events) and ("wanted_start", 10) in names(events)
    assert next(e for e in events if e.name == "police_chase").start == 16


def test_two_wanted_levels_in_a_row(profile):
    events = find(profile, ("1 white", 10, 25), ("1 red", 25, 40), ("2 white", 40, 55), ("2 red", 55, 60))
    assert [t for n, t in names(events) if n == "wanted_start"] == [10, 40]
    assert [t for n, t in names(events) if n == "escaped_police"] == [25, 55]


def test_a_very_short_blink_is_still_one_wanted_level(profile):
    """While the police search, a star can be lit for only two looks out of four. That went on for 17 seconds."""
    blink = [("1 grey", 40 + 0.8 * k, 40.2 + 0.8 * k) for k in range(30)]
    seen = [Run("stars", v, a, b, 2) for v, a, b in blink] + [
        Run("stars", "0", b + 0.2, b + 0.4, 2) for _, _, b in blink
    ]
    seen += [Run("stars", "0", 0, 19.8, 20), Run("stars", "1 grey", 20, 39.8, 100), Run("stars", "1 red", 64, 80, 80)]
    seen += [Run("stars", "0", 80.2, 200, 120)]
    events = find_events(sorted(seen, key=lambda r: r.start), [], profile.rules)
    assert names(events) == [("wanted_start", 20), ("escaped_police", 64), ("wanted_end", 64)]
    assert all(e.sure for e in events)


def test_two_short_misreadings_close_together_are_nothing(profile):
    seen = [Run("stars", "0", 0, 9.8, 10), Run("stars", "2 white", 10, 10.2, 2), Run("stars", "0", 10.4, 11, 4)]
    seen += [Run("stars", "2 white", 11.2, 11.4, 2), Run("stars", "0", 11.6, 90, 80)]
    assert find_events(seen, [], profile.rules) == []


def test_a_hot_area_alone_is_no_event(profile):
    assert find(profile, ("1 red", 55, 260)) == []


def test_nobody_escapes_when_nobody_was_looking(profile):
    """Only the outline was lit: a crime was reported, and the police never knew by whom."""
    events = find(profile, ("1 hollow", 10, 70))
    assert ("crime_reported", 10) in names(events) and "escaped_police" not in dict(names(events))
    events = find(profile, ("1 white", 10, 10.4), ("1 hollow", 10.6, 70))  # a bright background at first
    assert ("crime_reported", 10) in names(events) and "escaped_police" not in dict(names(events))
    events = find(profile, ("1 hollow", 10, 20), ("1 white", 20, 40), ("1 red", 40, 50))
    assert "escaped_police" in dict(names(events))
