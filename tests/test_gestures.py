import numpy as np
import pytest

from experiments.gestures import EDGES, Air, calibrate, gestures
from experiments.perform import room
from experiments.wind import PARTS, RATE


def test_measure_an_air_spectrum_and_reject_silence():
    rng = np.random.default_rng(16)
    t = np.arange(RATE * 2) / RATE
    notes = [(0.2, 0.48), (1.2, 0.48)]
    audio = rng.normal(0, 0.0001, len(t))
    for start, length in notes:
        audio += 0.2 * np.sin(t * 440 * 2 * np.pi) * ((t >= start) & (t < start + length))
    audio += rng.normal(0, 0.002, len(t)) * ((t > 0.78) & (t < 1.12))
    air = calibrate(audio, notes)
    assert air.frames > 12 and -60 < air.relative_db < -30
    assert np.linalg.norm(air.levels) == pytest.approx(1)
    assert len(air.levels) == len(EDGES) - 1
    with pytest.raises(ValueError):
        calibrate(audio * 0, notes)


def test_details_follow_chairs_and_replay_without_changing_the_notes():
    a = Air((1 / 3,) * 9, -37, 24)
    inputs = {k: a for k in PARTS}
    line = [
        {"part": 1, "start": t, "duration": 0.4, "load": 0.6, "pitch": p}
        for t, p in [(0.35, 64), (0.78, 65), (1.23, 65), (3.5, 72)]
    ]
    x = np.zeros((8, 4 * RATE), np.float32)
    x[1] = 0.1 * np.sin(np.arange(4 * RATE) * 0.04)
    copy = x.copy()
    layers, trace = gestures(line, inputs, x, 17)
    assert [i for _, i, kind, _, _ in trace if kind == "breath"] == [0, 3]
    assert len([1 for _, _, kind, _, _ in trace if kind == "attack"]) == 4
    for part, i, kind, start, n in trace:
        assert part == 1
        if kind == "breath":
            if i:
                assert start / RATE > line[i - 1]["start"] + 0.4
            assert (start + n) / RATE < line[i]["start"]
        if kind == "action":
            assert i != 2 and i != 0
    np.testing.assert_array_equal(x, copy)
    other, _ = gestures(line, inputs, x, 17)
    for k, y in layers.items():
        np.testing.assert_array_equal(y, other[k])
        assert np.isfinite(y).all()
        assert not y[0].any() and not y[2:].any()
    # Linearity of the fixed room lets each contribution be switched independently.
    total = sum(layers.values())
    np.testing.assert_allclose(
        room(x + total, 0.5, 20), room(x, 0.5, 20) + room(total, 0.5, 20), atol=2e-7
    )
