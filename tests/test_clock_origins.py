from dataclasses import dataclass
from fractions import Fraction

import pytest

from scripts.clock_origins import zero_notes


@dataclass(frozen=True)
class Note:
    quarter: Fraction
    pitch: int


def test_reference_lead_removed_before_any_decimal_canonicalization():
    notes = (Note(Fraction(21, 20), 60), Note(Fraction(23, 10), 66), Note(Fraction(21, 20), 60))
    shifted = zero_notes(notes, "quarter")
    assert [n.quarter for n in shifted] == [0, Fraction(5, 4), 0]
    assert notes[0].quarter == Fraction(21, 20)
    assert len(shifted) == len(notes)
    with pytest.raises(ValueError):
        zero_notes([], "quarter")
