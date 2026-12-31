"""Finding the big words on pictures that the game has coloured, in daylight and at night."""

import cv2
import numpy as np
import pytest

from gameplay_search import demo
from gameplay_search.demo import Script, _Painter
from gameplay_search.screen import FAST, MotionMeter, TextArea, filtered, reader, white_letters


@pytest.fixture(scope="module")
def painter():
    return _Painter(Script(10, banners=[(0, 1, "busted"), (1, 2, "wasted"), (2, 3, "FAILED")]))


@pytest.fixture(scope="module")
def area(profile):
    return TextArea(reader(), profile.text[0])


def street(brightness: int) -> np.ndarray:
    """A picture with soft shapes in many colours and some noise, dark at night and bright at noon."""
    random = np.random.default_rng(brightness)
    soft = cv2.resize(random.random((18, 32, 4), np.float32), (1280, 720), interpolation=cv2.INTER_CUBIC)
    light = brightness * (0.55 + 0.9 * soft[..., :1]) * (0.8 + 0.4 * soft[..., 1:]) + random.normal(
        0, 4, (720, 1280, 1)
    )
    return np.clip(light, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("brightness", [25, 70, 120, 170, 215])
@pytest.mark.parametrize(
    "words, colour, event",
    [("busted", "blue", "busted"), ("wasted", "red", "wasted"), ("FAILED", "red", "mission_failed")],
)
def test_big_words_on_a_coloured_picture(painter, area, brightness, words, colour, event):
    frame = demo.coloured(street(brightness), colour)
    picture = painter.banner[words]
    painter._write(frame, picture, 640 - picture.shape[1] // 2, 352 - picture.shape[0] // 2, (235, 235, 235))
    assert area.read(frame) == event


@pytest.mark.parametrize("brightness", [90, 130, 200])
def test_normal_daylight_is_not_searched_for_words(brightness):
    assert not filtered(street(brightness)[259:446, 320:960])


def test_an_empty_picture():
    for value in (0, 255):
        assert filtered(np.full((187, 640, 3), value, np.uint8)) == (value == 0)


def test_a_word_that_a_fire_hides_is_read_from_its_white_alone(painter, profile):
    class Weak:
        """A text reader that gives up as soon as there is anything but black and white."""

        txts, boxes = ("WASTED",), ([[0, 0], [9, 0], [9, 90], [0, 90]],)

        def __call__(self, strip, use_cls):
            nothing = type("Nothing", (), {"txts": None, "boxes": None})
            return self if (strip[..., 0] == strip[..., 2]).all() else nothing

    frame = demo.coloured(street(60), "red")
    assert TextArea(Weak(), profile.text[0]).read(frame) == ""  # nothing white, so nothing to try again
    painter._write(frame, painter.banner["wasted"], 400, 300, (235, 235, 235))
    assert TextArea(Weak(), profile.text[0]).read(frame) == "wasted"


def test_only_the_white_of_a_picture(painter):
    night = street(25)[259:446, 320:960]
    assert white_letters(night) is None
    frame = demo.coloured(street(150), "red")
    cv2.circle(frame, (420, 300), 60, (150, 150, 255), -1)  # something burns
    painter._write(frame, painter.banner["wasted"], 460, 300, (235, 235, 235))
    letters = white_letters(frame[259:446, 320:960])
    assert letters.shape == (94, 320, 3) and letters[:, 72:].max() == 255 and letters[:, :64].max() == 0


def test_standing_still_walking_and_driving():
    meter, picture = MotionMeter(), street(120)
    for i in range(30 * FAST):
        step = 0 if i < 10 * FAST else 2 if i < 20 * FAST else 60  # pixels between two looks
        meter.add(i / FAST, np.roll(picture, step * i, axis=1))
    ((a, b),) = meter.stills()
    assert a <= 0.4 and b == pytest.approx(9.8, abs=0.3)
    ((a, b),) = meter.calm()
    assert a <= 0.4 and b == pytest.approx(21, abs=0.4)  # it takes a second to be sure that the car moves


def test_a_cut_a_fade_and_a_jolt():
    """A fade to white is one cut, not one per step. A jolt inside a scene is a jump, not a cut."""
    red, blue = street(120), street(150)
    red[..., :2] //= 3
    blue[..., 1:] //= 3
    meter = MotionMeter()
    for i in range(20 * FAST):
        t = i / FAST
        frame = red if t < 8 else blue
        if 4 <= t < 4.2:
            frame = np.roll(red, 90, axis=1)  # something hits the car
        if t >= 14:
            white = min(1.0, (t - 13.8) / 0.8)
            frame = (blue * (1 - white) + 255 * white).astype(np.uint8)
        meter.add(t, frame)
    assert meter.cuts[0] == 8.0 and len(meter.cuts) == 2 and 14 <= meter.cuts[1] <= 14.6
    jumps = [t for t, _ in meter.jumps()]
    assert jumps and all(3.9 <= t <= 4.3 for t in jumps)
