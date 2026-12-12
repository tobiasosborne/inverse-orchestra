"""Original rhythmic sequences with known timing and no release metadata."""

from itertools import pairwise

import numpy as np
import pytest

from experiments.conductor.acoustics import evidence
from experiments.longform import alternatives, infer
from experiments.longform.reader import _trim
from experiments.longform.recurrence import matches, repeated_tone
from experiments.longform.tempo import Tempo


def excerpt(counts, dt, pickup=0, splits=2):
    durations = np.broadcast_to(dt, sum(counts) + pickup)
    t = np.r_[0, np.cumsum(durations)] + 0.12
    start = np.r_[pickup, pickup + np.cumsum(counts[:-1])].astype(int)
    z = np.full((2, int((t[-1] + 0.9) * 50)), -10.0)
    ix = np.rint(50 * t[:-1]).astype(int)
    z[0, ix] = 6.0
    z[1, ix[start]] = 6.0
    notes = []
    for j, width in enumerate(durations):
        if j in start:
            notes.append((t[j], t[j] + width * 1.35, 40 + j % 7, 0))
        for k in range(splits):
            a = t[j] + k * width / splits
            notes.append((a, a + 0.8 * width / splits, 68 + j % 5 + k, 1))
    return {"beat": z}, np.array(notes), t


@pytest.mark.parametrize(
    ("count", "dt", "splits", "meter"),
    [(2, 0.75, 3, (6, 8)), (3, 0.22, 2, (3, 8))],
)
def test_subdivision_modes(count, dt, splits, meter):
    d, notes, t = excerpt((count,) * 12, dt, splits=splits)
    options = alternatives(d, notes, limit=3)
    assert options[0].meters == (meter,) * 12
    assert len({c.meters for c in options}) >= 2
    assert all(a.score >= b.score for a, b in pairwise(options))
    np.testing.assert_allclose(options[0].downbeats, t[:-1:count], atol=0.03)


def test_tempo_reset_avoids_doubling_the_meter():
    steps = np.r_[np.full(18, 0.45), np.full(18, 0.77)]
    d, notes, t = excerpt((3,) * 12, steps)
    c = infer(d, notes)
    assert c.meters == ((3, 4),) * 12
    np.testing.assert_allclose(c.downbeats, t[:-1:3], atol=0.04)


def test_meter_change_and_indexed_positions():
    counts = (3,) * 8 + (4,) * 8
    d, notes, t = excerpt(counts, 0.5)
    c = infer(d, notes)
    assert c.meters == tuple((k, 4) for k in counts)
    np.testing.assert_allclose(c.downbeats, t[np.r_[0, np.cumsum(counts[:-1])]], atol=0.03)


def test_pickup_and_anonymous_input():
    d, notes, _ = excerpt((3,) * 12, 0.5, pickup=1)
    original = infer(d, notes)
    ignored = alternatives({**d, "id": "ignored", "bar_count": 1}, notes[::-1])
    assert original.pickup == 1
    assert original.as_dict() == ignored[0].as_dict()


def fixed(seconds, period):
    return Tempo(
        np.array([0, seconds * 50]),
        np.full(2, period * 50),
        np.ones(2),
        np.ones(2),
        np.zeros(2),
        period * 50,
    )


def test_repetition_supports_counting_across_a_gap():
    t = np.array([0.3, 1.8, 3.3, 7.8, 9.3])
    notes = np.column_stack((t, t + 0.4, np.full(len(t), 50), np.zeros(len(t))))
    e = evidence({"beat": np.full((2, 500), -10.0)}, notes)
    spans = repeated_tone(e, fixed(10, 0.5), 3)
    assert [n for a, b, n in spans] == [3, 3, 9, 3]


def test_chroma_context_matches_a_transferred_phrase():
    d, notes, _ = excerpt((3,) * 30, 0.5)
    # Copy a ten-bar gesture one octave higher after a contrasting middle.
    transfer = notes[notes[:, 0] < 15].copy()
    transfer[:, :2] += 30
    transfer[:, 2] += 12
    contrast = notes[notes[:, 0] < 30]
    e = evidence(d, np.r_[contrast, transfer])
    pairs = matches(e, fixed(46, 0.5), 3)
    exact = [x for x in pairs if abs(abs(x.start - x.other_start) - 30) < 0.04]
    assert len(exact) >= 5


def test_audience_bursts_require_a_break_and_no_clear_pulses():
    d, notes, _ = excerpt((3,) * 4, 0.5)
    t = np.array([12, 12.1, 12.7, 12.95, 13.8, 13.91])
    bursts = np.column_stack((t, t + 0.1, np.arange(70, 76), np.zeros(len(t))))
    beat = np.pad(d["beat"], ((0, 0), (0, 600)), constant_values=-10)
    mixed = np.r_[notes, bursts]
    np.testing.assert_array_equal(_trim(mixed, beat), notes)
    beat[0, 620:720:25] = 6
    np.testing.assert_array_equal(_trim(mixed, beat), mixed)


def test_bad_inputs():
    with pytest.raises(ValueError):
        alternatives({}, [], limit=0)
    with pytest.raises(ValueError):
        infer({"beat": np.zeros(50)}, [(0, 1, 65, 0)])
