"""Diagnostic costs should change interpretation without access to target identity."""

import numpy as np

from scripts.library_grade import classify
from scripts.library_identity import decisions


def test_dynamic_marginalization_and_range_are_independent():
    grid = np.zeros((2, 128, 5, 2, 48))
    grid[..., 0] = 1
    grid[0, :, 2, :, 1] = 1
    grid[1, :, :, :, 1] = 0.15
    query = np.zeros((1, 2, 48))
    query[..., 0] = 1
    p = np.array([60])
    ranges = np.array([[48, 72], [48, 72]])
    answers = decisions(grid, ranges, p, query)
    assert len(answers) == 12
    baseline = classify(grid[:, None], p, query)[0]
    assert np.array_equal(answers["fixed_linear"], baseline)
    for metric in ("linear", "db", "mixed"):
        assert answers[f"fixed_{metric}"].item() == 1
        assert answers[f"marginal_{metric}"].item() == 0
        assert answers[f"marginal_{metric}_range"].item() == 0
    outside = decisions(grid, np.array([[84, 96], [48, 72]]), p, query)
    for metric in ("linear", "db", "mixed"):
        assert outside[f"marginal_{metric}"].item() == 0
        assert outside[f"marginal_{metric}_range"].item() == 1
