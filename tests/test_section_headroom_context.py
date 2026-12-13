"""Family attribution and complete synthetic inventory checks."""

import numpy as np

from experiments.section_headroom.audit import diagnose
from experiments.section_headroom.propose import BUDGETS, METHODS
from orchestra.parts import NTRAIN, PARTS
from scripts.section_headroom_context import describe, marginal


def test_overlapping_donors_have_first_and_last_marginal_gains():
    issued = np.zeros((2, len(PARTS)), bool)
    issued[0, 8] = issued[1, 5] = True
    allowed = np.ones((2, NTRAIN), bool)
    # A missing clarinet could borrow either the violin or trumpet onset.
    values = marginal(np.array([2]), [(0, 1)], issued, allowed)
    assert values["Strings"][2].tolist() == [0, 1]
    assert values["Brass"][2].tolist() == [0, 1]
    assert values["active"][2] == 1
    # If only the string candidate is on time, it is indispensable.
    required = marginal(np.array([2]), [(0,)], issued, allowed)
    assert required["Strings"][2].tolist() == [1, 1]
    assert required["Brass"][2].tolist() == [0, 0]


def test_repeated_target_under_a_sustain_still_needs_an_attack():
    ref = np.array([[0.2, 0.3, 64, 8], [0.2, 0.3, 64, 8], [0.2, 0.3, 64, 2], [0.4, 0.5, 64, 8]])
    emitted = np.array([[0.2, 0.6, 64, 8, 0, 0.80]])
    p = np.zeros((1, NTRAIN))
    p[0, 8] = 0.8
    p[0, 2] = 0.12
    data = {
        "meta": emitted[:, :3],
        "single": emitted,
        "three": emitted,
        "single_scores": p,
        "three_scores": p,
        "raw": np.array([[0.2, 64, 0, 1]]),
        "membership": np.array([[0, -1, -1, -1, -1]]),
    }
    empty = np.empty((0, 9))
    data.update(proposals=empty, sham=empty)
    data.update({f"{k}_{round(100 * t)}": empty for k in METHODS for t in BUDGETS})
    checked = diagnose(ref, data)
    result = checked["by_section"]
    assert sum(result["three"]) == 1
    assert checked["fixed_slots"]["three"] == 1
    assert sum(result["three_active"]) == 2 and sum(result["pool"]) == 2
    assert sum(result["near"]) == 3 and sum(result["total"]) == 4
    causes = describe(ref, data)
    assert causes["prior_missing"][8] == 1
    assert causes["repeated_missing"][8] == 1
    assert causes["three_Strings"][2].tolist() == [1, 1]
