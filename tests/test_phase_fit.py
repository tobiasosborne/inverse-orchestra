"""Asset-free checks of physical holdout boundaries and matched phase controls."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.phase_fit import Loss, Plan, Source, fit
from experiments.phase_fit.events import PAST, SHIFT, SPAN, positions


def tone(plan, pitch, cents=0, drift=0):
    t = (np.arange(plan.size) - plan.size / 2) / plan.rate
    f = 440 * 2 ** ((pitch - 69 + cents / 100) / 12)
    speed = f * (2 ** (drift / 1200) - 1) / 0.072
    h = np.arange(1, plan.partials + 1)[:, None]
    angle = 2 * np.pi * (t * f + 0.5 * speed * t * t) * h + 0.74 * h**2
    return (np.cos(angle) / h).sum(axis=0)


def test_disjoint_prediction_blocks():
    p = Plan()
    ids = np.arange(SPAN)
    a, b, x = p.split(ids[SHIFT:])
    c, d, y = PAST.split(ids[: PAST.size])
    assert np.array_equal(x, y)
    assert np.array_equal(a, d)
    assert a.max() < x.min() <= x.max() < b.min()
    assert c.max() < d.min() < d.max() < y.min()
    assert len(set(np.r_[a, b, c, d]) & set(y)) == 0
    assert min(x.min() - a.max(), b.min() - x.max()) > 0.0039 * p.rate
    assert not np.shares_memory(a, ids)
    assert not np.shares_memory(b, ids)


def test_target_and_guard_masked_from_all_fits():
    plan = Plan()
    x = tone(plan, 69) + tone(plan, 60)
    a, b, w = plan.split(x)
    sources, background = [Source(69), Source(70)], [Source(60)]
    original = fit(a, b, sources, background)
    x[plan.slices[0].stop : plan.slices[1].start] *= -1
    u, v, z = plan.split(x)
    changed = fit(u, v, sources, background)
    for branch in ("coherent", "independent"):
        before, after = getattr(original, branch), getattr(changed, branch)
        for key in ("frequency", "slope", "coefficients"):
            assert np.array_equal(getattr(before, key), getattr(after, key))
    assert np.array_equal(original.waveforms(), changed.waveforms())
    assert original.evaluate(w).gain("signed")[0] > changed.evaluate(z).gain("signed")[0]
    assert np.allclose(original.evaluate(w).gain("blind"), changed.evaluate(z).gain("blind"))


def test_chirp_recovers_independent_partial_phases():
    plan = Plan()
    a, b, w = plan.split(tone(plan, 69, 18, 16))
    options = [Source(69 + j) for j in (0, -1, 1, -12, 12)]
    moving = fit(a, b, options)
    steady = fit(a, b, options, plan=replace(plan, drift=False))
    result = moving.evaluate(w)
    assert result.gain("signed")[0] > 0.97
    assert result.gain("signed")[0] > steady.evaluate(w).gain("signed")[0] + 0.1
    assert np.argmax(result.gain("signed")) == 0
    assert np.argmax(result.gain("blind")) == 0
    assert max(result.gain("scrambled")) <= 0
    assert np.std(np.angle(moving.coherent.coefficients[0])) > 1


def test_magnitude_search_does_not_know_phase():
    plan = Plan()
    a, b, x = plan.split(tone(plan, 67, -24, -16) + tone(plan, 55))
    options, context = [Source(67), Source(66)], [Source(55)]
    normal = fit(a, b, options, context)
    reversed_right = fit(a, -b, options, context)
    assert np.array_equal(normal.independent.coefficients, reversed_right.independent.coefficients)
    assert np.array_equal(normal.independent.frequency, reversed_right.independent.frequency)
    assert not np.array_equal(normal.coherent.coefficients, reversed_right.coherent.coefficients)
    assert np.allclose(normal.evaluate(x).gain("blind"), reversed_right.evaluate(x).gain("blind"))


def test_rival_order_and_signal_level_do_not_change_budgets():
    plan = Plan()
    a, b, x = plan.split(tone(plan, 65) + tone(plan, 72))
    options, context = [Source(65), Source(66), Source(96)], [Source(72)]
    forward = fit(a, b, options, context)
    backward = fit(a * 2, b * 2, options[::-1], context)
    assert forward.coherent.coefficients.shape == (4, 8)
    np.testing.assert_allclose(forward.evaluate(x).gains, backward.evaluate(2 * x).gains[::-1])
    assert forward.evaluate(x).gain("signed")[0] > 0


def test_complex_loss_is_parseval_weighted_signed_error():
    plan = Plan()
    a, b, x = plan.split(tone(plan, 59))
    model = fit(a, b, [Source(59), Source(60)])
    diff = x - model.waveforms()
    window = np.hanning(len(x) + 1)[:-1]
    expected = ((window * diff) ** 2).sum(axis=1) / ((x * window) ** 2).sum()
    assert np.allclose(model.evaluate(x).ratios[:, 1], expected)
    assert np.allclose(model.evaluate(x).ratios[:, 0], (diff**2).sum(axis=1) / (x**2).sum())


def test_nonoverlapping_repeated_observations_and_energy_pooling():
    n = Plan().size
    ids = positions(0.7, 1.3, 200000)
    assert len(ids) == 3 and min(np.diff(ids)) >= n
    assert len(positions(0.5, 0.57, 200000)) == 1
    first = Loss(np.array([[1.0], [0.2]]), np.array([4.0]))
    second = Loss(np.array([[1.0], [0.8]]), np.array([1.0]))
    np.testing.assert_allclose(Loss.combine([first, second]).gains, [[0.68]])


def test_reject_empty_and_nonfinite_observations():
    plan = Plan()
    a, b, x = plan.split(tone(plan, 55))
    with pytest.raises(ValueError):
        fit(a, b, [])
    with pytest.raises(ValueError):
        fit(a, b * np.nan, [Source(55)])
    with pytest.raises(ValueError):
        fit(a, b, [Source(55)]).evaluate(x[:-1])
