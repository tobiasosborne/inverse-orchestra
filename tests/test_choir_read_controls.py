"""Small independent checks on the two graders and synthesis boundaries."""

import numpy as np
import pytest

from experiments.singing import PITCH_MIN
from scripts.choir_read_forecast import performance
from scripts.choir_read_grade import channels, sample_set, set_metrics, split_proxy
from scripts.choir_read_listen import clip
from scripts.singing_proxy import sample


def test_set_sampling_agrees_with_mono_aria_convention():
    roll = np.zeros((55, 250), bool)
    roll[31, :100] = True
    roll[15, 75:180] = True
    actual = sample_set(roll, 50, 5)
    truth = sample(np.where(roll[31], PITCH_MIN + 31, 0), 50) | sample(
        np.where(roll[15], PITCH_MIN + 15, 0), 50
    )
    assert np.array_equal(actual, truth)


def test_wrong_pitch_and_false_voice_are_both_charged():
    gold = np.array([[0, 1, 1], [0, 0, 0], [1, 0, 0]], bool)
    guess = np.array([[1, 1, 0], [0, 0, 1], [1, 0, 0]], bool)
    result = set_metrics(guess, gold, 5)
    assert result["matches"] == 2
    assert result["expected"] == 3 and result["estimated"] == 4
    assert result["wrong_cells_while_silent"] == 1
    assert result["wrong_cells_while_sung"] == 1
    assert result["multi"]["pitch_set_f1"] == 0.5
    assert result["seconds_with_false_voice"] == pytest.approx(0.2)


def test_pitch_union_differs_from_role_assignment(tmp_path):
    events = [[0.0, 1.0, 72.0, 0.0, 1.0, 69.0, 74.0], [0.2, 0.8, 72.0, 1.0, 1.0, 68.0, 71.0]]
    name = tmp_path / "take.mid"
    performance(events, name)
    parts = split_proxy(name, tmp_path)
    assert parts.sum() == 8 and parts.any(0).sum() == 5
    truth = np.array([[72], [65], [56], [48]])
    observed = truth[[1, 0, 2, 3]]
    assert channels(observed, truth, np.ones_like(truth, bool))["all"]["f1"] == 0.5


def test_audition_clips_dynamics_and_limits():
    rows = clip(
        [[0.0, 2.0, 60.0, 1.0, 0.8, 50.0, 90.0], [3.0, 5.0, 70.0, 2.0, 0.7, 30.0, 50.0]], 0.5, 1.5
    )
    assert rows == [(0.0, 1.0, 60, 1, 0.8, 60, 80)]
