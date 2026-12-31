"""Sentences and the plan we expect. "a > b" means b comes after a."""

import pytest

from gameplay_search.query import parse

PLANS = {
    "lost the cops, then crashed right after": "escaped_police >20 crash",
    "lost the cops then crashed": "escaped_police >180 crash",
    "got busted right after crashing": "crash >20 busted",
    "crashed right after losing the cops": "escaped_police >20 crash",
    "after I lost the cops, I crashed": "escaped_police >180 crash",
    "After losing the cops I crashed": "escaped_police >180 crash",
    "right after escaping the police I got wasted": "escaped_police >20 wasted",
    "as soon as I shook the cops off I hit a tree": "escaped_police >20 crash",
    "died before losing the cops": "wasted >180 escaped_police",
    "before I got busted, I crashed": "crash >180 busted",
    "police chase that ended with me getting busted": "police_chase ends busted",
    "chased by police until I got busted": "police_chase ends busted",
    "explosion while being chased": "police_chase during explosion",
    "while being chased by the cops, the car flipped": "police_chase during car_flip",
    "flipped my car during a shootout": "shootout during car_flip",
    "smashed into a wall when running from the cops": "police_chase during crash",
    "mission failed after a car chase": "police_chase >180 mission_failed",
    "crashed into the water": "water_landing",
    "ran into a boat": "crash",
    "hit a street light during a police chase": "police_chase during crash",
    "hit a street lamp": "crash",
    "drove the boat to a house": "'drove boat house'",
    "drove a red truck into a wall": "crash",
    "driving a car at night": "'driving car night'",
    "ran into the traffic": "crash",
    "rammed the bus": "crash",
    "collided with a police car": "crash",
    "drove the car off the bridge into the river": "water_landing",
    "drove off the pier into the sea and died": "water_landing >180 wasted",
    "someone called the cops on me and then I got a wanted level": "crime_reported >180 wanted_start",
    "shot a cop then lost the police 30 seconds later": "shootout >45 escaped_police",
    "crashed within 10 seconds of losing the wanted level": "crash near10 wanted_end",
    "crashed, flipped over, exploded": "crash >180 car_flip >180 explosion",
    "got away": "escaped_police",
    "I died": "wasted",
    "car chase": "police_chase",
    "crashed when I lost the cops": "escaped_police when crash",
    "police chase crash explosion": "police_chase >180 crash >180 explosion",
    "no longer wanted": "wanted_end",
    "failed the mission": "mission_failed",
    "passed the mission": "mission_passed",
    "driving along the beach at sunset": "'driving along beach sunset'",
    "the helicopter scene at night": "'helicopter night'",
    "find the clip where I lost the cops": "escaped_police",
    "blew up the gas station near the motel": "explosion+'gas station near motel'",
}


def written(plan) -> str:
    out = []
    for i, step in enumerate(plan.steps):
        if i:
            link = plan.links[i - 1]
            out.append({"after": f">{link.within:.0f}", "near": f"near{link.within:.0f}"}.get(link.kind, link.kind))
        text = f"'{step.describe}'" if step.describe else ""
        out.append("+".join(x for x in ("|".join(step.events), text) if x))
    return " ".join(out)


@pytest.mark.parametrize("sentence", PLANS)
def test_plan(profile, sentence):
    assert written(parse(sentence, profile)) == PLANS[sentence]


@pytest.mark.parametrize(
    "sentence, stars", [("five star police chase", 5), ("got 3 stars", 3), ("wasted with six stars", 6)]
)
def test_star_count(profile, sentence, stars):
    assert parse(sentence, profile).steps[0].stars == stars


def test_without_is_admitted(profile):
    assert parse("escaped the police without crashing", profile).notes
    assert not parse("no longer wanted", profile).notes


@pytest.mark.parametrize(
    "sentence",
    [
        "",
        "   ",
        "???",
        "the a of",
        "then",
        "after, before",
        "right after",
        "🙂",
        "x" * 500,
        "while",
        "and and and then",
    ],
)
def test_odd_sentences_do_not_break_it(profile, sentence):
    parse(sentence, profile)
