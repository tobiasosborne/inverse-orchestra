"""Printed navigation, incomplete-cell policy and fixed elapsed-quarter diagnostics."""

from fractions import Fraction

import pytest

from scripts.classical_path_check import grades, windows


def example():
    row = {
        "part": "S00D01",
        "bar": 1,
        "pitch": 60,
        "offset": "0",
        "duration": "1/2",
        "step": "C",
        "alter": 0,
        "octave": 4,
    }
    sample = {
        "format": "classical-score-sample/1",
        "total_bars": 2,
        "source_parts": ["S00D01", "S00D02"],
        "coverage": [
            {"part": p, "bar": 1, "meter": [3, 4], "length": "1/2"} for p in ("S00D01", "S00D02")
        ]
        + [{"part": "S00D01", "bar": 2, "meter": [3, 4], "length": "3"}],
        "omissions": [{"part": "S00D02", "bar": 2, "reason": "unreadable"}],
        "events": [row, row | {"bar": 2, "pitch": 72, "octave": 5}],
    }
    guide = {
        "occurrences": [
            {
                "physical_bar": n,
                "occurrence": i,
                "duration_quarters": length,
                "performance_offset_quarters": q,
            }
            for n, i, length, q in [(1, 1, "1/2", "0"), (1, 2, "1/2", "1/2"), (2, 1, "3", "1")]
        ],
        "total_occurrences": 3,
        "total_notated_duration_quarters": "4",
    }
    return sample, guide


def test_each_reprise_counts_and_incomplete_bars_are_omitted():
    source, guide = example()
    spans = windows(source, guide)
    assert len(spans) == 2 and spans[1].start == Fraction(1, 2)
    item = {
        "bar": 1,
        "part": "S00D01",
        "pitch": 60,
        "spelling": ("C", 0, 4),
        "offset": 0,
        "duration": Fraction(1, 2),
    }
    predicted = {
        "grid": [((4, 4), Fraction(4))],
        "notes": [
            item,
            item | {"part": "S00D02"},
            item | {"offset": Fraction(1, 2), "duration": 1},
            item | {"offset": 1},
        ],
    }
    result = grades(spans, predicted)["unchanged"]
    assert result["pitch"]["matched"] == 2
    assert result["part_span"]["matched"] == 1
    assert result["pitch"]["predicted"] == 3 and result["pitch"]["reference"] == 2


def test_reference_aided_offset_never_replaces_primary():
    source, guide = example()
    spans = windows(source, guide)
    row = {
        "bar": 1,
        "part": "S00D02",
        "pitch": 60,
        "spelling": ("C", 0, 4),
        "offset": 2,
        "duration": Fraction(1, 2),
    }
    result = grades(spans, {"grid": [((4, 4), Fraction(4))], "notes": [row]})
    assert result["unchanged"]["pitch"]["matched"] == 0
    assert result["windows"][0]["oracle_local"]["pitch"]["matched"] == 1
    assert result["windows"][0]["oracle_local"]["part"]["matched"] == 0
    assert result["windows"][0]["oracle_local"]["section"]["matched"] == 1
    guide["occurrences"][1]["performance_offset_quarters"] = "1"
    with pytest.raises(ValueError, match="traversal"):
        windows(source, guide)
