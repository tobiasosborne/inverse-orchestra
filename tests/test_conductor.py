"""Original, deterministic acoustic fixtures for the competing clock reader."""

import json
from collections import Counter

import numpy as np
import pytest

from experiments.conductor import Clock, alternatives, infer
from experiments.conductor.acoustics import evidence
from experiments.conductor.meters import faster, opening
from experiments.conductor.reader import predict
from experiments.duet.write import count_events, ledger, playback, write
from orchestra.evidence import Event
from scripts.conductor_duet import arrange
from scripts.conductor_study import relative_fit


def performance(counts, period, pickup=0, splits=2):
    n = sum(counts) + pickup
    times = np.r_[0, np.cumsum(np.broadcast_to(period, n))] + 0.12
    z = np.full((2, int((times[-1] + 0.9) * 50)), -10.0)
    index = np.rint(50 * times[:-1]).astype(int)
    z[0, index] = 6.0
    starts = np.r_[pickup, pickup + np.cumsum(counts[:-1])].astype(int)
    z[1, index[starts]] = 6.0
    notes = []
    for j, dt in enumerate(np.diff(times)):
        if j in starts:
            notes.append((times[j], times[j] + dt * 1.35, 40 + j % 7, 0))
        for k in range(splits):
            t = times[j] + k * dt / splits
            notes.append((t, t + 0.8 * dt / splits, 68 + j % 5 + k, 1))
    return {"beat": z}, np.array(notes), times


@pytest.mark.parametrize(
    ("count", "period", "splits", "meter"),
    [(2, 0.50, 2, (2, 4)), (3, 0.21, 2, (3, 8)), (2, 0.75, 3, (6, 8)), (3, 0.80, 3, (9, 8))],
)
def test_pulse_and_written_unit_are_separate(count, period, splits, meter):
    d, notes, t = performance((count,) * 12, period, splits=splits)
    c = infer(d, notes)
    assert c.meters == (meter,) * 12
    np.testing.assert_allclose(c.downbeats, t[:-1:count], atol=0.031)


def test_anonymous_rivals_and_continuous_rubato_map(tmp_path):
    steps = 0.5 + 0.035 * np.sin(np.arange(37) / 3)
    d, notes, times = performance((3,) * 12, steps, pickup=1)
    events = [Event(a, b, int(p), int(k), 1.0, 1.0) for a, b, p, k in notes]
    bank = alternatives({**d, "id": "irrelevant"}, events, limit=4)
    other = infer({**d, "room": "ignored"}, notes[::-1])
    c = bank[0]
    assert c.as_dict() == other.as_dict()
    assert c.pickup == 1
    assert len({(v.pickup, v.meters) for v in bank}) == len(bank) == 4
    np.testing.assert_allclose(c.downbeats, times[1:-1:3], atol=0.025)
    saved = Clock.from_dict(json.loads(json.dumps(c.as_dict(), allow_nan=False)))
    points = np.linspace(-1, c.bars[-1] + 1, 200)
    np.testing.assert_allclose(saved.position(saved.time(points)), points, atol=1e-10)
    draft = arrange(saved, notes)
    file = tmp_path / "score.musicxml"
    write(draft, file)
    assert count_events(file) == Counter(ledger(draft))
    playback(draft, tmp_path / "score.mid")


def test_change_preserves_later_bar_positions():
    counts = (3,) * 8 + (4,) * 8
    d, notes, times = performance(counts, 0.50)
    c = infer(d, notes)
    assert c.meters == tuple((n, 4) for n in counts)
    np.testing.assert_allclose(c.time(c.bars), times[np.r_[0, np.cumsum(counts)]], atol=0.021)


def test_faster_reading_retains_the_original_pickup():
    d, notes, _ = performance((3,) * 8, 0.5, pickup=1)
    t = np.r_[0, 0.3 + np.arange(13)]
    c = Clock(t, np.arange(14), np.r_[0, 1 + np.arange(5) * 3], ((3, 4),) * 5, 1)
    rival = faster(evidence(d, notes), c)
    assert rival.pickup == c.pickup
    assert len(rival.meters) == 9
    np.testing.assert_array_equal(rival.downbeats[::2], c.downbeats)
    merged = opening(c)
    assert not merged.pickup
    np.testing.assert_array_equal(merged.downbeats[1:], c.downbeats[1:])


def test_sparse_and_invalid_inputs():
    d = {"beat": np.full((2, 10), -12.0)}
    c = infer(d, [(0, 0.1, 60, 0)])
    assert np.isfinite(c.score)
    with pytest.raises(ValueError):
        infer(d, [])
    with pytest.raises(ValueError):
        infer(d, [(0.01, 0.0, 60, 1)])
    with pytest.raises(ValueError):
        infer({"beat": np.full((2, 10), np.nan)}, [(0, 0.1, 60, 0)])
    with pytest.raises(ValueError):
        alternatives(d, [(0, 0.1, 60, 0)], limit=0)
    with pytest.raises(ValueError):
        Clock.from_dict(dict(c.as_dict(), bars=[0, 3]))


def test_conditional_ranker_only_adjusts_clip_paths(tmp_path):
    # The same within-group preference despite a between-group offset.
    names = ("attack", "cut")
    x = np.array([[0, 1], [1, 1], [20, 1], [21, 1]], float)
    mean, scale, w = relative_fit(x, np.array([0, 1, 0, 1]), [2, 2])
    dest = tmp_path / "fit.npz"
    np.savez(
        dest,
        features=names,
        mean=mean,
        scale=scale,
        weights=w,
        without_repeats=False,
        without_phrases=False,
    )
    x[2:, 1] = 0
    base = np.ones(4)
    scores = predict(dest, names, x, base)
    assert scores[0] < scores[1]
    np.testing.assert_array_equal(scores[2:], base[2:])
    with pytest.raises(ValueError):
        predict(dest, names[::-1], x, base)
