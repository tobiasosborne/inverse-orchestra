"""Exploratory extension controls with no recordings or cached predictions."""

import numpy as np

from experiments.phase_fit import Source, fit
from scripts.phase_fit_onset import ARMS, DEFAULT, RATE, Reader, continue_at, design, pair, remove
from symphony.score import Attack, Chair


def test_removing_odd_partials_preserves_every_other_control():
    t = np.arange(DEFAULT.size) / RATE
    samples = np.sin(2 * np.pi * 440 * t) + 0.4 * np.sin(2 * np.pi * 660 * t)
    a, b, x = DEFAULT.split(samples)
    original = fit(a, b, [Source(69), Source(57)], [Source(76)])
    reduced = remove(original, slice(0, None, 2))
    assert np.array_equal(reduced.waveforms()[0], original.waveforms()[0])
    for key in ("coherent", "independent"):
        before = getattr(original, key)
        after = getattr(reduced, key)
        assert np.array_equal(before.frequency, after.frequency)
        assert np.array_equal(before.slope, after.slope)
        assert np.array_equal(before.coefficients[:, 1::2], after.coefficients[:, 1::2])
        assert not after.coefficients[1:, ::2].any()
        assert before.coefficients[1:, ::2].any()
    odd = original.evaluate(x).gain("signed") - reduced.evaluate(x).gain("signed")
    assert odd[0] > 0.7 and odd[1] < 0.3


def test_phase_continuation_across_disjoint_blocks():
    t = np.arange(2 * RATE) / RATE
    signal = np.sin(2 * np.pi * 440 * t)
    n = Attack(1, 1.4, 69, Chair(8, 1), 90, 1, 1, 0)
    clean = pair(Reader(signal, [n]), n)
    signal[RATE:] *= -1
    restart = pair(Reader(signal, [n]), n)
    np.testing.assert_allclose(clean[3], restart[3], atol=1e-10)
    assert clean[0, 13] > 0.95
    assert clean[0, 14] < 0.01
    assert restart[0, 14] > 3.5


def test_zero_forecast_interval_and_same_fit_are_identity():
    signal = np.random.default_rng(6251).normal(size=DEFAULT.size)
    a, b, _ = DEFAULT.split(signal)
    model = fit(a, b, [Source(60), Source(61)], [Source(52)])
    new = continue_at(model, model, 0)
    assert np.array_equal(model.waveforms(), new.waveforms())


def test_feature_controls_have_matching_dimensions():
    prior = np.random.default_rng(777).normal(size=(7, 54))
    z = np.zeros((7, 6, 15))
    z[:, -1] = 2
    z[:, 3] = 3
    dims = {k: design(prior, z, k).shape[1] for k in ARMS}
    assert dims["signed"] == dims["blind"] == dims["shift"] == dims["magnitude"] == 69
    assert dims["overtone"] == dims["renewal"] == 64
    assert dims["post"] == 59
    for name in ARMS:
        assert np.array_equal(design(prior, z, name)[:, :54], prior)
    assert not np.array_equal(design(prior, z, "signed"), design(prior, z, "shift"))
