from itertools import combinations

import numpy as np

from experiments.singing import FRAMES, RATE, SAMPLES
from scripts import singing_data as data


def test_recordings_are_grouped_by_singer_and_piece():
    for mapping in (data.SINGERS, data.VOICES):
        for a, b in combinations(mapping.values(), 2):
            assert not set(a) & set(b)
    assert set.union(*data.SINGERS.values()) == set(range(1, 30))


def test_unvoiced_unknown_and_speed_controls(monkeypatch):
    x = np.arange(FRAMES) / data.FPS
    table = np.column_stack([x, np.full(FRAMES, 220.0), np.full(FRAMES, 0.9)])
    table[:3, 2] = [0.0, 0.42, 0.61]
    monkeypatch.setattr(data, "contour", lambda _: table)
    record = {
        "voice": {"corpus": "cantoria", "name": "example", "singer": "voice"},
        "start": 0.0,
        "speed": 1.0,
    }
    assert data.target(record)[:4].tolist() == [0.0, -1.0, 57.0, 57.0]
    record["speed"] = 2.0
    assert data.target(record)[10] == 69.0
    assert not data.target({"voice": None}).any()


def test_mix_keeps_fixed_positions_without_clipping_source(monkeypatch):
    x = np.sin(2 * np.pi * 440 * np.arange(RATE * 12) / RATE).astype("float32")
    monkeypatch.setattr(data, "samples", lambda _: x)
    y, t = data.cut(None, 0.5)
    assert len(y) == SAMPLES and t == 2.0
    y[:] = 0
    assert x.std() > 0.6
    dry = data.hall(x[:SAMPLES], np.random.default_rng(42))
    assert np.isfinite(dry).all() and len(dry) == SAMPLES


def test_silent_controls_share_audio_but_keep_their_trial_identity():
    signal = np.zeros(200, np.float32)
    a, d = data.identity(signal, {})
    b, e = data.identity(signal, {a})
    c, f = data.identity(signal, {a, b})
    assert len({a, b, c}) == 3 and d == e == f == a
