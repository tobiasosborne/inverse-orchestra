import numpy as np
import pytest

from experiments.conductor import Clock
from symphony.quantize import arrange
from symphony.score import PPQ, Attack, Chair


def clock():
    return Clock(np.arange(9) * 0.5, np.arange(9.0), np.array([0.0, 4.0, 8.0]), ((4, 4), (2, 2)))


def play(k, p, t, duration):
    return Attack(t, t + duration, p, Chair(k), 75, 0.9, 0.8)


def test_same_repeated_values_for_different_articulations():
    dry, full = [
        arrange([play(0, 69, t, length) for t in np.arange(8) * 0.5], clock())
        for length in (0.115, 0.48)
    ]
    assert dry.ledger() == full.ledger()
    assert all(n.stop - n.start == PPQ and n.detached for n in dry.notes)
    assert all(not n.detached for n in full.notes)
    assert dry.bars[1].meter == (2, 2)
    assert dry.validate_evidence(1e-5)["maximum_seconds"] < 1e-5


def test_independent_attacks_keep_desk_identity_and_releases():
    events = [
        play(8, 76, 0.01, 0.46),
        play(8, 67, 0.03, 0.46),
        play(8, 69, 0.5, 0.49),
        play(8, 69, 0.51, 0.5),
        play(9, 58, 1.0, 1.95),
        play(9, 65, 1.01, 0.45),
    ]
    score = arrange(events, clock())
    assert len(score.notes) == len(events)
    assert score.attacks[0].chair.desk == 1 and score.attacks[1].chair.desk == 2
    assert {score.attacks[i].chair.desk for i in [2, 3]} == {1, 2}
    assert len({n.stop for n, a in score.rows() if a.part == 9}) == 2
    assert len({n.voice for n, a in score.rows() if a.part == 9}) == 2
    assert {a.pitch for a in score.attacks} == {a.pitch for a in events}


def test_grouped_triplet_survives_tempo_changes():
    c = Clock(
        np.array([0.05, 0.68, 1.13, 1.78, 2.24, 2.9, 3.8]),
        np.arange(7.0),
        np.array([0.0, 3.0, 6.0]),
        ((3, 4), (6, 8)),
    )
    events = [play(0, 66 + i, float(c.time(i / 3)), 0.19) for i in range(3)]
    result = arrange(events, c)
    assert [n.start for n in result.notes] == [0, 8, 16]
    assert [b.meter for b in result.bars] == [(3, 4), (6, 8)]
    assert result.time(24) == pytest.approx(0.68)


def test_short_opening_right_aligned_and_empty_rejected():
    c = Clock(
        np.array([0.20, 0.50, 2.0, 3.8]),
        np.array([0.0, 0.5, 3.5, 6.5]),
        np.array([0.0, 0.5, 3.5, 6.5]),
        ((3, 4),) * 3,
        pickup=0.5,
    )
    score = arrange([play(0, 68, 0.2, 0.26), play(2, 69, 0.49, 0.5)], c)
    assert score.bars[0].short and [n.start for n in score.notes] == [0, 12]
    with pytest.raises(ValueError):
        arrange([], c)
