import numpy as np
import pytest

from scripts.layers_grade import compare, review_counts
from scripts.room_decay import RATE, blind_decay, channel, probe_decay
from scripts.room_pauses import pauses


def test_response_has_known_decay():
    for seconds in (0.4, 1.2):
        assert probe_decay(channel(seconds, 123)[: int(0.35 * RATE)]) == pytest.approx(
            seconds, rel=0.1
        )


def test_quiet_and_continuous_signals_do_not_supply_a_decay():
    for v in (0.0, 0.1):
        x = np.full(RATE * 2, v)
        assert not pauses(x)
        assert blind_decay(x)["seconds"] is None
        assert probe_decay(x) is None


def test_measure_late_decay_in_a_gap():
    t = np.arange(RATE * 2) / RATE
    rng = np.random.default_rng(42)
    x = rng.normal(size=len(t)) * 10 ** (-3 * np.maximum(t - 0.1, 0) / 0.9)
    x += 0.01 * rng.normal(size=len(t))
    assert pauses(x) == pytest.approx([0.9], rel=0.15)


def test_blocked_edits_track_the_cost_of_abstaining():
    truth = np.array([[0.1, 0.5, 62], [0.6, 0.9, 64]])
    record = {"proposal": 62, "before": 64, "vetoes": ["sustained"]}
    reasons = review_counts([record | {"frame": t} for t in (10, 30, 70)], truth)
    assert (
        reasons["blocked_harmful"] == reasons["blocked_helpful"] == reasons["blocked_ungraded"] == 1
    )
    assert reasons["veto_sustained"] == 3
    report = compare([(0.1, 0.2, 62), (0.12, 0.5, 62)], truth, [64])
    assert report["onset"] == [1, 2, 2]
    assert report["unseen"] == [1, 2, 1]
