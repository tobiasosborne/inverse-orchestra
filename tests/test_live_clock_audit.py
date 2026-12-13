import numpy as np
import pytest

from scripts.live_clock_audit import profile


def test_rate_and_origin_are_diagnostic_only():
    gold = np.arange(128, dtype=float)
    measured = (gold + 1.5) * 2
    result = profile(measured, gold, tolerance=0)
    assert result["unadjusted"]["accuracy"] == 0
    assert result["origin_only"]["accuracy"] < 0.02
    assert result["rate_and_origin"] == {
        "correct": 128,
        "accuracy": 1.0,
        "factor": "1/2",
        "subtract_quarters": "3/2",
    }
    np.testing.assert_array_equal(measured, (gold + 1.5) * 2)


def test_one_transformation_cannot_hide_a_local_slip():
    gold = np.arange(256, dtype=float)
    measured = gold.copy()
    measured[128:] += 2
    result = profile(measured, gold)
    assert result["unadjusted"]["accuracy"] == result["rate_and_origin"]["accuracy"] == 0.5
    with pytest.raises(ValueError):
        profile(measured[:-1], gold)
