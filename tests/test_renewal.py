import numpy as np
import pytest

from experiments.renewal.learn import fit, labels, pack
from experiments.renewal.observe import RATE, WIDTHS, grid, observe, phase_bend
from experiments.renewal.read import ARMS, choose, motions, posterior, split
from scripts.renewal_grade import audit


def held():
    return np.array(
        [
            [0.10, 0.95, 68, 8, 7, 0.55],
            [0.13, 1.43, 68, 9, 8, 0.35],
            [0.70, 1.25, 68, 8, 9, 0.4],
            [0.7, 1.9, 70, 12, 10, 0.5],
        ]
    )


def test_allowed_positions_inside_holds_only():
    rows = held()
    candidates = grid(rows, 170)
    selected = candidates[candidates[:, 0] == 0, 1]
    assert selected[0] == 21 and selected[-1] == 59
    assert (candidates[:, 0] != 3).all()
    for i, t in candidates:
        a, b, p, k = rows[i, :4]
        assert a < t / 100 <= b - 0.04 + 1e-8
        assert np.min(abs(rows[(rows[:, 2] == p) & (rows[:, 3] == k), 0] - t / 100)) > 0.1
    assert grid(rows[:0], 170).shape == (0, 2)


def test_training_does_not_repeat_an_already_detected_onset():
    rows = held()
    offered = np.array([[0, 25], [0, 38], [1, 38], [0, 48]])
    truth = np.array([[0.19, 0.25, 68, 8], [0.40, 0.64, 68, 8], [0.48, 0.8, 69, 8]])
    assert labels(offered, rows, truth).tolist() == [False, True, False, False]


def test_constant_phase_rate_is_free_and_phase_reset_survives():
    t = np.arange(110)
    z = np.exp(1j * t[:, None] * np.array([[0.03, 0.82, 1.7]]))
    assert np.max(abs(phase_bend(z))) < 1e-8
    z[60:] *= -1
    assert phase_bend(z)[59] > 1.9
    assert phase_bend(z)[53] == pytest.approx(0, abs=1e-8)


def test_acoustic_sham_moves_only_waveform_evidence():
    t = np.arange(4 * RATE) / RATE
    samples = np.sin(2 * np.pi * 415 * t) * (t < 0.53)
    a, x = observe(held(), samples)
    b, y = observe(held(), samples, displaced=True)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(x[:, :9], y[:, :9])
    assert x.shape == (len(a), 46)
    assert np.max(abs(x[:, 9:] - y[:, 9:])) > 0.1
    assert np.isfinite(observe(held(), np.zeros_like(t))[1]).all()
    with pytest.raises(ValueError):
        observe(held(), samples[:300])


def test_non_maxima_are_rejected_only_on_the_same_pitch_and_section():
    rows = held()
    pairs = np.array([[0, 24], [0, 26], [0, 33], [1, 26]])
    p = np.array([0.9, 0.8, 0.5, 0.75])
    chosen = choose(rows, pairs, p, cutoff=0.45)
    assert [r[:2] for r in chosen] == [(0, 24), (0, 33), (1, 26)]
    assert len(choose(rows, pairs, p, budget=2)) == 2
    assert choose(rows, pairs, p, budget=0) == []
    out = split(rows, chosen)
    assert audit(out, rows) == 2
    assert len(out) == len(rows) + 3
    np.testing.assert_allclose(out[(out[:, 3] == 8) & (out[:, 0] < 0.7), 1], [0.24, 0.33, 0.95])
    corrupted = out.copy()
    corrupted[0, 0] = 0.123
    with pytest.raises(ValueError):
        audit(corrupted, rows)
    with pytest.raises(ValueError):
        split(rows, [(0, 150, 0.9)])


def test_archived_numeric_trees_agree_and_short_notes_abstain():
    from threadpoolctl import threadpool_limits

    x = np.random.default_rng(6251).normal(size=(318, 46)).astype(np.float32)
    with threadpool_limits(1):
        estimators = fit(x, (x[:, 0] + x[:, 3]) > 0)
        trees = {k: pack(c, x[:, : WIDTHS[k]]) for k, c in estimators.items()}
        for name, c in estimators.items():
            features = x[:, : WIDTHS[name]]
            np.testing.assert_allclose(
                posterior(trees[name], features), c.predict_proba(features)[:, 1]
            )
    rows = held()
    rows[:, 1] = rows[:, 0] + 0.09
    output = motions(trees, rows, np.zeros(2 * RATE))
    assert set(output) == set(ARMS)
    for result in output.values():
        np.testing.assert_array_equal(result, rows)


def test_paired_budgets_are_per_recording():
    rows = held()
    models = {k: {"bias": 0.0, "trees": []} for k in WIDTHS}
    data = motions(models, rows, np.zeros(2 * RATE))
    counts = {k: len(data[k]) for k in (*WIDTHS, "displaced")}
    assert len(set(counts.values())) == 1
    assert len(data["full"]) > len(rows) == len(data["strict"])
    assert audit(data["full"], rows) > 0
