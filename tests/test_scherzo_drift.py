from fractions import Fraction

import pytest

from scripts.scherzo_drift import compare_lags, profile
from symphony.score import Attack, Bar, Chair, Score, Written


def test_lag_preserves_dense_repetitions_but_a_reference_matches_only_once():
    estimates = [(0, 60), (0, 60), (1, 60), (2, 60), (4, 61)]
    target = [(10, 60), (10, 60), (12, 60), (14, 61)]
    rows = compare_lags(target, estimates, 0, 4, [0, 10], 1)
    assert rows[0] == {
        "quarter_shift": "10",
        "predicted": 3,
        "reference": 2,
        "matches": 2,
        "f1": 0.8,
    }
    assert rows[1]["matches"] == 0 and rows[1]["reference"] == 0
    assert compare_lags([], [], 0, 1, [3, 1, 0, -1])[0]["quarter_shift"] == "0"
    with pytest.raises(ValueError):
        compare_lags([], [], 0, 1, [])


def test_separate_windows_distinguish_initial_displacement_from_an_internal_change():
    notes = tuple(Written(i, 24 * i, 24 * (i + 1)) for i in range(8))
    attacks = tuple(Attack(i, i + 0.9, 60 + i, Chair(8), 64, 0.7, 0.5, i) for i in range(8))
    score = Score((Bar(0, 96, 4, 4), Bar(96, 192, 4, 4)), ((0, 0.0), (192, 8.0)), attacks, notes)
    ref = [(Fraction(i) + Fraction(1 if i < 4 else 3, 2), 60 + i) for i in range(8)]
    report = profile(score, ref, 1)
    assert [r["best"]["quarter_shift"] for r in report] == ["1/2", "3/2"]
    assert all(r["zero"]["matches"] == 0 and r["best"]["f1"] == 1 for r in report)
    assert report[1]["time"] == [4.0, 8.0]
