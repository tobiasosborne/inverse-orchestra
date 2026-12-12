import numpy as np
import pytest

from experiments.duet.concert import events, perform
from experiments.duet.players import SOURCE, closest, fit
from scripts.duet_players import coordination
from scripts.night_duet import midi, reduce_score
from scripts.night_ferry import midi as wind_midi
from scripts.night_ferry import notation


def test_reduction_is_a_new_three_staff_score(tmp_path):
    original = tmp_path / "wind.mid"
    wind_midi(notation()[0], original)
    rows, step = reduce_score(original)
    duet = tmp_path / "duet.mid"
    midi(duet, rows, step)
    replay, tempo = events(duet)
    assert rows == replay and tempo == step
    assert len(rows) == 304 and len({r[0] for r in rows}) == 3
    assert max(r[2] for r in rows) == 72


def test_estimated_timbre_can_sound_a_different_pitch():
    t = np.arange(4 * SOURCE) / SOURCE
    x = 0.1 * np.sin(2 * np.pi * 440 * t)
    known = np.array([[a, a + 0.32, 69, 1] for a in np.arange(0.15, 3.8, 0.4)])
    profile = fit(x, known, False)
    shape, _ = closest(profile, 72)
    assert shape.shape == (2, 32)
    assert shape[1, 0] > 0.95
    assert "events" not in profile and all(v.size < 500 for v in profile.values())
    bank = {name + "_" + k: v for name in ("piano", "violin") for k, v in profile.items()}
    bank["timing"] = np.array([0.01, 0.01, 0.03, 0.35])
    rows = [(0, 0, 0.4, 72, 76), (1, 0, 0.5, 67, 65), (2, 0, 0.8, 48, 55)]
    rendered, trace = perform(bank, rows, 0.5)
    assert len(trace) == 3 and not any(e["observed"] for e in trace)
    assert np.isfinite(rendered).all() and abs(rendered).max() == pytest.approx(0.89)
    np.testing.assert_array_equal(rendered, perform(bank, rows, 0.5)[0])


def test_relative_timing_summary_ignores_outlying_attacks():
    p = [[a, a + 0.25, 55, 0] for a in range(6)]
    v = [[a + 0.02, a + 0.27, 80, 1] for a in range(6)]
    estimates = coordination(np.array([*p, *v, [7.0, 7.5, 72, 1]]), np.arange(8) * 0.5)
    np.testing.assert_allclose(estimates, [0.02, 0, 0, 0], atol=1e-10)
    with pytest.raises(ValueError):
        coordination(np.array(p), np.arange(4))
