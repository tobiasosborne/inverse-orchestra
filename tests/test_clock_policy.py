"""Conservative reflow is separate from the original pulse-count experiment."""

import numpy as np
import pytest

from experiments.conductor import Clock
from experiments.pulse_policy import choose
from scripts.clock_reprint import write
from symphony.score import Attack, Chair


def _clock():
    return Clock(
        np.array([0.2, 1.1, 2.0, 2.9, 3.8]),
        np.array([0.0, 3, 6, 9, 12]),
        np.arange(0.0, 13.0, 3.0),
        ((6, 8),) * 4,
    )


def _proposals():
    source = _clock()
    t = np.r_[0.0, source.times]
    q = np.array([0.0, 0.75, 6.75, 9.75, 15.75, 18.75])
    revised = Clock(t, q, np.r_[0.0, np.arange(0.75, 19, 3.0)], ((6, 8),) * 7, 0.75)
    report = {
        "opening": {"seconds": 0.0, "quarters": 0.75},
        "sections": [
            {
                "unit_quarters": 0.5,
                "first_bar": 0,
                "past_bar": 4,
                "meter": [6, 8],
                "initial_phase": 0,
                "edits": [
                    {"start": 0.2, "stop": 1.1, "old_count": 6, "new_count": 12, "review": False},
                    {"start": 2.0, "stop": 2.9, "old_count": 6, "new_count": 12, "review": True},
                ],
            }
        ],
    }
    return source, revised, report


def test_independent_pulse_decisions_and_physical_continuity():
    source, proposed, history = _proposals()
    original, _ = choose(source, proposed, history)
    assert original is proposed
    restrained, audit = choose(source, proposed, history, restrict=True)
    assert restrained.pickup == 0.75 and len(audit["accepted"]) == 1
    assert len(audit["deferred"]) == 1 and audit["deferred"][0]["review"]
    result, detail = choose(source, proposed, history, restrict=True, subdivision=True)
    assert result.pickup == 0.5 and detail["pickup_change"]["step"] == 0.5
    assert np.allclose(result.position(source.times), [0.5, 6.5, 9.5, 12.5, 15.5])
    assert np.allclose(result.downbeats, [0.2, 0.65, 1.1, 2.0, 2.9])
    assert result.times[-1] == source.times[-1]
    assert len(result.meters) == 6


def test_no_source_edit_or_invented_pickup():
    clock = _clock()
    unchanged, _ = choose(clock, clock, {"sections": []}, restrict=True, subdivision=True)
    assert unchanged is clock
    events = tuple(
        Attack(float(t), float(t + 0.3), 60 + i, Chair(0), 92, 0.8, 0.9)
        for i, t in enumerate(clock.times[:-1])
    )
    score, _ = write(events, clock)
    assert score.attacks == events and len(score.notes) == 4
    assert abs(score.time(0) - 0.2) < 1e-8


def test_offset_at_a_meter_change_is_preserved_when_a_faster_passage_is_accepted():
    original = Clock(
        np.array([0.0, 2.0, 4.0, 5.0]),
        np.array([0.0, 4.0, 8.0, 11.0]),
        np.array([0.0, 4.0, 8.0, 11.0]),
        ((4, 4), (4, 4), (3, 4)),
    )
    candidate = Clock(
        np.array([0.0, 2.0, 4.0, 5.0]),
        np.array([0.0, 2.0, 4.0, 7.0]),
        np.array([0.0, 4.0, 7.0]),
        ((4, 4), (3, 4)),
    )
    report = {
        "sections": [
            {
                "unit_quarters": 1.0,
                "first_bar": 0,
                "past_bar": 2,
                "meter": [4, 4],
                "initial_phase": 0,
                "edits": [
                    {"start": 0.0, "stop": 4.0, "old_count": 8, "new_count": 4, "review": False}
                ],
            }
        ]
    }
    result, _ = choose(original, candidate, report, restrict=True)
    assert result.meters == candidate.meters and result.time(result.bars[1]) == pytest.approx(4.0)
