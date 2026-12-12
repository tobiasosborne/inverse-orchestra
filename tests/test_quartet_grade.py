from fractions import Fraction as F

import pytest

from scripts.quartet_grade import compare, marks
from scripts.strings_grade import NAMES, empty


def one(part=0, bar=0, key=0):
    out = {name: empty() for name in NAMES}
    for staff in out.values():
        staff["bars"] = [("3/4", key, F(3))] * 2
    out[NAMES[part]]["notes"].append((F(bar * 3), F(1), 60, 28, bar, F(0)))
    return out


def test_wrong_staff_and_failed_exports():
    result = marks(one(), one(part=1))
    assert result["written"]["f1"] == 1 and result["written_part"]["f1"] == 0
    assert marks(one(), one(bar=1))["written_part"]["f1"] == 0
    wrong_key = marks(one(), one(key=1))
    assert wrong_key["meter_lengths"] and not wrong_key["same_grid"]
    assert marks(one(), {})["written_part"]["f1"] == 0


def test_work_level_pairing():
    data = {
        name: {"written_part": {"by_work": dict(enumerate(values))}}
        for name, values in [("linked", [0.1, 0.4, 0.7]), ("baseline", [0.2, 0.1, 0.7])]
    }
    result = compare(data, "baseline")
    assert result["wins"] == result["losses"] == result["ties"] == 1
    assert result["delta"] == pytest.approx(0.2 / 3)
    assert result["min_leave_one_out"] < 0
