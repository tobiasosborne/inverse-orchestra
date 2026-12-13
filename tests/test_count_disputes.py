from dataclasses import replace

import numpy as np
import pytest

from experiments.bridge.sync import Match
from experiments.count_disputes import Pages, compare
from symphony.score import Bar, Score


def pair():
    times = np.linspace(0, 60, 1501)
    match = Match(times, times, np.ones_like(times), 0, True)
    base = Pages(np.arange(0, 61, 2, dtype=float), tuple(range(1, 31)), ((3, 4),) * 30)
    return base, match


def test_only_persistent_disputes_are_called_and_gaps_are_kept():
    left, m = pair()
    right = Pages(np.r_[0:18:2, 18:24:3, 24:62:2], tuple(range(1, 30)), ((3, 4),) * 29)
    report = compare(left, right, m)
    assert report["changes"] == [{"from": 2, "through": 4, "change": 1, "skipped": 1}]
    assert [r["offset"] for r in report["stable"]] == [0, 1]
    clipped = replace(m, trust=((m.left < 12) | (m.left > 24)).astype(float))
    data = compare(left, left, clipped)
    assert not data["changes"] and len(data["stable"]) == 2
    assert "left" not in data["blocks"][2]


def test_empty_timeline_and_meter_mismatch_defer_all_changes():
    base, m = pair()
    assert not compare(base, base, replace(m, accepted=False))["stable"]
    other = replace(base, meters=((6, 8),) * 30)
    report = compare(base, other, m)
    assert not report["stable"] and not any(r["same_meter"] for r in report["blocks"])
    with pytest.raises(ValueError):
        compare(base, base, m, window=0)
    with pytest.raises(ValueError):
        replace(base, edges=np.zeros_like(base.edges))


def test_display_numbers_and_end_times_use_the_edition_not_fitted_offsets():
    empty = Score((Bar(0, 12, 3, 8), Bar(12, 48, 3, 8)), ((0, 0.0), (12, 1.0), (48, 4.0)), (), ())
    marks = Pages.from_score(empty)
    assert marks.labels == (0, 1)
    assert marks.index(np.array([1.0, 2.5])).tolist() == [1.0, 1.5]
    assert np.isnan(marks.index(-1))
    base, _ = pair()
    x = np.arange(0.0, 70.0, 0.025)
    edge = Match(x, x, np.ones_like(x), 0, True)
    assert not compare(base, base, edge)["changes"]
