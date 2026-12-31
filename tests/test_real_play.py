"""What the program read in eleven minutes of real GTA 6 play, and the events a person sees there.

Only the readings are kept, no pictures. They come from the public recordings of OpenMOSS (GTAVI-preview on
Hugging Face), parts 33 and 36. Times are seconds from the start of each stretch.
"""

from gameplay_search.rules import find_events
from gameplay_search.screen import Run


def play(*pieces):
    return [Run("word" if v.isalpha() else "stars", v, a, b, looks) for v, a, b, looks in pieces]


def found(profile, runs):
    return [(e.name, round(e.start, 1), e.sure) for e in find_events(runs, [], profile.rules)]


def test_two_chases_that_both_end_in_busted(profile):
    """The first star flashes while the police are on their way. Busted comes two seconds after the stars go."""
    flashes = [
        ("1 grey", 77.8, 77.8, 1), ("1 white", 78.0, 78.0, 1), ("1 grey", 78.2, 78.2, 1), ("1 white", 78.4, 78.8, 3),
        ("1 grey", 79.0, 79.0, 1), ("0", 79.2, 79.2, 1), ("1 grey", 79.4, 79.4, 1), ("1 white", 79.6, 79.6, 1),
        ("1 grey", 79.8, 79.8, 1), ("0", 80.0, 80.6, 4), ("1 white", 80.8, 81.4, 4), ("1 grey", 81.6, 81.6, 1),
        ("0", 81.8, 81.8, 1), ("1 grey", 82.0, 82.0, 1), ("1 white", 82.2, 82.2, 1), ("1 grey", 82.4, 82.6, 2),
        ("1 white", 82.8, 82.8, 1), ("1 grey", 83.0, 83.0, 1), ("1 white", 83.2, 83.2, 1), ("0", 83.4, 83.4, 1),
        ("1 white", 83.6, 83.6, 1),
    ]  # fmt: skip
    runs = play(
        ("0", 0.0, 77.6, 81),
        *flashes,
        ("2 white", 83.8, 178.6, 475),
        ("0", 178.8, 228.0, 63),
        ("busted", 180.8, 182.6, 10),
        ("1 grey", 228.2, 231.4, 17),
        ("1 white", 231.6, 262.6, 156),
        ("0", 262.8, 275.6, 25),
        ("busted", 264.8, 266.6, 10),
    )
    assert found(profile, runs) == [
        ("wanted_start", 77.8, True),
        ("police_chase", 78.4, True),
        ("wanted_up", 83.8, True),
        ("wanted_end", 178.8, True),
        ("busted", 180.8, True),
        ("wanted_start", 228.2, True),
        ("police_chase", 231.6, True),
        ("wanted_end", 262.8, True),
        ("busted", 264.8, True),
    ]


def test_an_escape_by_boat_with_a_menu_opened_halfway(profile):
    """The police search for a minute and a half and lose the trail. Opening a menu hides the red star for 4 s."""
    runs = play(
        ("0", 0.0, 7.4, 10),
        ("1 grey", 7.6, 93.6, 431),
        ("1 red", 93.8, 98.2, 23),
        ("0", 98.4, 102.4, 17),
        ("1 red", 102.6, 121.8, 97),
        ("0", 122.0, 163.8, 54),
    )
    assert found(profile, runs) == [
        ("wanted_start", 7.6, True),
        ("escaped_police", 93.8, True),
        ("wanted_end", 93.8, True),
    ]


def test_a_recording_that_starts_with_stars_and_ends_in_wasted(profile):
    """The star was there from the first picture, so nobody saw it appear. How it went away is not certain either."""
    runs = play(("1 white", 0.0, 7.4, 38), ("0", 7.6, 196.4, 201), ("wasted", 180.0, 183.8, 20))
    assert found(profile, runs) == [
        ("escaped_police", 7.6, False),
        ("wanted_end", 7.6, False),
        ("wasted", 180.0, True),
    ]
