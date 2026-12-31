import numpy as np
import pytest

from gameplay_search.demo import Script, _Painter
from gameplay_search.stars import StarReader


def crop(frame):
    return frame[8:56, 1104:1272]


@pytest.fixture(scope="module")
def painter():
    return _Painter(Script(10))


@pytest.fixture(scope="module")
def reader(profile):
    return StarReader(profile.stars)


@pytest.mark.parametrize("colour", ["white", "grey", "red"])
@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 6])
def test_every_count_and_colour_on_every_background(reader, painter, count, colour):
    for background in (0, 40, 90, 140, 200, 250):
        frame = np.full((720, 1280, 3), background, np.uint8)
        painter.stars(frame, count, colour, 0.0)
        seen = reader.read(crop(frame))
        assert (seen.count, seen.colour) == (count, colour), background


@pytest.mark.parametrize("background", [0, 20, 60, 100])
def test_hollow_star(reader, painter, background):
    frame = np.full((720, 1280, 3), background, np.uint8)
    painter.stars(frame, 1, "hollow", 0.0)
    seen = reader.read(crop(frame))
    assert (seen.count, seen.colour) == (1, "hollow")


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize(
    "background", [(8, 8, 8), (40, 60, 40), (90, 90, 90), (150, 170, 160), (210, 220, 225), (70, 40, 60)]
)
def test_a_red_outline_means_the_same_as_a_red_star(reader, painter, background, count):
    """The police are gone and the area is still hot. It is not a newly reported crime."""
    frame = np.full((720, 1280, 3), background, np.uint8)
    painter.stars(frame, count, "outline", 0.0)
    seen = reader.read(crop(frame))
    assert (seen.count, seen.colour) == (count, "red")


def test_a_dark_star_in_front_of_something_red_is_not_red(reader, painter):
    """A blinking star shows what is behind it, for example the red clock in a shop."""
    for red in (60, 90, 120):
        frame = np.full((720, 1280, 3), (30, 40, 45), np.uint8)
        frame[:60, 1236:1262] = (25, 25, red)
        frame[:60, 1236:1246] = (40, 60, 70)
        painter.stars(frame, 1, "off", 0.0)
        assert reader.read(crop(frame)).colour != "red"


def test_unlit_stars_are_not_counted(reader, painter):
    for background in (60, 150, 250):
        frame = np.full((720, 1280, 3), background, np.uint8)
        painter.stars(frame, 0, "white", 0.0)
        assert reader.read(crop(frame)).count == 0


def test_a_busy_picture_without_stars(reader):
    """Coloured noise is worse than any game picture. One false look in two hundred does no harm: three have to agree."""
    random, wrong = np.random.default_rng(3), 0
    for scale in (2, 5, 9, 16):
        for _ in range(100):
            noise = random.integers(0, 256, (48 // scale + 2, 168 // scale + 2, 3), np.uint8)
            picture = np.kron(noise, np.ones((scale, scale, 1), np.uint8))[:48, :168]
            wrong += reader.read(picture).count > 0
    assert wrong <= 2


@pytest.mark.parametrize("dx, dy, scale", [(-40, 22, 1.0), (-12, 6, 1.0), (-30, 10, 1.2), (0, 0, 0.85)])
def test_a_moved_or_resized_star_row_is_found(reader, painter, profile, dx, dy, scale):
    """Some screen settings move the star row. The program has to notice by itself."""
    import cv2

    from gameplay_search.stars import StarFinder

    finder = StarFinder(reader, profile.stars["box"])
    shift = np.float32([[scale, 0, (1 - scale) * 1248 + dx], [0, scale, (1 - scale) * 29.3 + dy]])

    def shown(t, count, colour="white"):
        frame = painter.background(t)
        painter.stars(frame, count, colour, 0.0)
        return cv2.warpAffine(frame, shift, (1280, 720), borderMode=cv2.BORDER_REPLICATE)

    for n in range(30):
        finder.see(n * 4.0, shown(n * 4.0, [0, 0, 1, 2, 3, 0][n % 6]))
    place = finder.place()
    assert (
        place
        and abs(place.x - (1248 + dx)) < 1.6
        and abs(place.y - (29.3 + dy)) < 1.6
        and abs(place.scale - scale) < 0.03
    )
    for count in range(1, 7):
        for colour in ("white", "grey", "red"):
            seen = reader.read(reader.crop(shown(3.0, count, colour), profile.stars["box"], place))
            assert (seen.count, seen.colour) == (count, colour)


def test_no_place_is_made_up_when_there_are_no_stars(reader, painter, profile):
    from gameplay_search.stars import StarFinder

    finder = StarFinder(reader, profile.stars["box"])
    for n in range(40):
        finder.see(n * 4.0, painter.background(n * 4.0))
    assert finder.place() is None


@pytest.mark.parametrize(
    "change",
    [
        lambda f: np.clip(f * 1.3, 0, 255).astype(np.uint8),
        lambda f: (f * 0.85).astype(np.uint8),
        lambda f: np.roll(f, (1, -1), (0, 1)),
        lambda f: np.clip(255 * (f / 255) ** 0.8, 0, 255).astype(np.uint8),
    ],
    ids=["brighter", "darker", "one pixel off", "lighter shadows"],
)
def test_other_consoles_and_settings(reader, painter, change):
    for t in (1.0, 4.0, 7.0):
        for count, colour in ((1, "white"), (3, "white"), (6, "white"), (2, "grey"), (2, "red")):
            frame = painter.background(t)
            painter.stars(frame, count, colour, 0.0)
            seen = reader.read(crop(change(frame)))
            assert seen.count == count
            assert seen.colour == colour or (seen.colour == "between" and colour in ("white", "grey"))
