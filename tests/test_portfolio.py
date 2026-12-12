import numpy as np
import pytest

from experiments.portfolio.classifier import features, predict
from experiments.portfolio.exercises import RATE, SECTIONS, exercise, perform
from scripts.portfolio_listen import paired


def test_paired_ensembles_share_timing_and_contain_distinct_registers():
    a = exercise(4)
    assert a == exercise(4) and a != exercise(5)
    assert 2 <= len({e.seat for e in a}) <= 6
    assert {e.part for i in range(len(SECTIONS)) for e in exercise(i)} == set(SECTIONS)

    def tone(event, seed):
        return np.sin(2 * np.pi * 440 * np.arange(RATE // 3) / RATE)

    x = perform(4, a[:5], None, tone)
    assert 0 < np.max(abs(x)) <= 1
    assert np.array_equal(x, perform(4, a[:5], None, tone))


def test_matched_head_ignores_ambiguous_audio_labels():
    truth = np.array([[0.1, 0.4, 62, 1, 1], [0.12, 0.3, 62, 2, 2], [0.6, 0.8, 62, 2, 2]])
    heard = {"meta": truth[[0, 2]], "repair": np.ones(2)}
    ref, idx = paired(heard, truth)
    assert ref.tolist() == [2] and idx.tolist() == [1]


def test_portfolio_classifier_has_no_pickle_or_label_inputs():
    x = features([60, 68], np.ones((2, 3)), np.zeros((2, 6)), np.zeros((2, 8)))
    w = np.zeros((len(SECTIONS), x.shape[1] + 1))
    w[4, 0] = 1.0
    out = predict(x, w)
    assert out.argmax(1).tolist() == [4, 4]
    assert np.allclose(out.sum(axis=1), 1)
    with pytest.raises(ValueError):
        predict(x, w[:-1])
