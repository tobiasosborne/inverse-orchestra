"""Nested scoring uses identical estimates and non-overlapping recordings."""

from dataclasses import replace

import numpy as np

from experiments.phase_fit import Source, fit
from scripts.phase_fit_horizon import WIDE, WIDTHS, centers, nested


def test_slots_are_distinct_and_in_the_first_passage():
    samples = 1234567
    times = centers(samples)
    ordered = np.sort(times.ravel())
    assert len(ordered) > 20 and min(np.diff(ordered)) > WIDE.size
    assert ordered[0] - WIDE.size // 2 >= 0
    assert ordered[-1] + WIDE.size // 2 <= samples // 2
    assert np.array_equal(centers(samples), times)
    assert (times[:, 0] < times[:, 1]).any() and (times[:, 0] > times[:, 1]).any()


def test_only_the_scored_interval_changes():
    x = np.random.default_rng(6251).normal(size=WIDE.size)
    a, b, held = WIDE.split(x)
    model = fit(a, b, [Source(58), Source(69)], plan=WIDE)
    for width in WIDTHS:
        plan = replace(WIDE, hold=width, gap=4 + (96 - width) // 2)
        u, v, w = plan.split(x)
        assert np.array_equal(u, a) and np.array_equal(v, b)
        direct = fit(u, v, [Source(58), Source(69)], plan=plan)
        assert np.array_equal(direct.coherent.coefficients, model.coherent.coefficients)
        assert np.array_equal(direct.independent.coefficients, model.independent.coefficients)
        np.testing.assert_allclose(direct.evaluate(w).ratios, nested(model, held, width).ratios)
