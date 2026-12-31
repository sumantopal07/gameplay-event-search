"""Hearing a crash under sirens and music: the deep thud is still there when nothing else is."""

import numpy as np

from gameplay_search.sound import RATE, loud_moments, thuds


def chase(hits=(), seconds=40):
    """A loud siren, music and an engine, with a deep thud at every hit."""
    t = np.arange(seconds * RATE) / RATE
    random = np.random.default_rng(3)
    siren = 0.30 * np.sin(2 * np.pi * (900 * t - 60 * np.cos(2 * np.pi * 0.7 * t)))
    music = 0.10 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 2 * t) > 0)
    engine = 0.02 * np.sin(2 * np.pi * 70 * t) + 0.01 * random.standard_normal(len(t))
    audio = siren + music + engine
    for at in hits:
        n, i = int(0.35 * RATE), int(at * RATE)
        audio[i : i + n] += 0.16 * np.sin(2 * np.pi * 48 * t[:n]) * np.exp(-t[:n] * 9)
    return audio.astype(np.float32)


def test_a_thud_under_a_siren_is_heard():
    hits = (9.0, 17.3, 31.6)
    audio = chase(hits)
    assert loud_moments(audio, 0.0) == []  # too quiet to stand out from the siren
    found = [t for t, _ in thuds(audio, 100.0)]
    assert len(found) == 3 and all(abs(t - 100 - h) <= 0.2 for t, h in zip(found, hits))


def test_sirens_and_music_alone_make_no_thud():
    assert thuds(chase(), 0.0) == []


def test_silence_and_very_short_sounds():
    assert thuds(np.zeros(20 * RATE, np.float32), 0.0) == [] and thuds(np.zeros(100, np.float32), 0.0) == []
