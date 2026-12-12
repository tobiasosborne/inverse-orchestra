"""Small checks that do not need the audio corpora."""

import numpy as np

from experiments.evaluate import candidate_stats, per_pitch
from experiments.rerank import adjust
from experiments.rhythm import apply, hypotheses
from orchestra.grade import counts


def test_pitch_partition_and_unisons():
    ref = np.array([[0.4, 0.8, 71, 1], [0.4, 0.8, 71, 2], [0.6, 1, 62, 8]])
    pred = np.array([[0.44, 0.8, 71, 1], [0.52, 0.8, 71, 2], [0.6, 1, 60, 8]])
    for sec in (True, False):
        assert np.array_equal(per_pitch(ref, pred, section=sec), counts(ref, pred, section=sec))
    y = np.array([[0, 1, 1], [1, 0, 0], [0, 0, 0]])
    stats = candidate_stats(y, np.array([[0.1, 0.2, 0.3], [0.2, 0.3, 0.1], [0.2, 0.3, 0.1]]))
    assert (stats["total"], stats["correct"], stats["single_total"]) == (2, 1, 1)


def test_meter_search_preserves_acoustic_decisions():
    est = np.array([[0.3, 0.8, 64, 8, 0.25, 404, 0.25], [0.8, 1.3, 67, 0, 0.5, 404, 0.25]])
    orig = est.copy()
    assert len(set(hypotheses())) == 54
    for h in hypotheses():
        out = apply(est, np.array([12, 24]), np.array([12, 12]), h)
        assert np.array_equal(out[:, :4], est[:, :4])
        assert np.all((0 <= out[:, 4]) & (out[:, 4] < 1))
        assert np.allclose(out[:, 6] * h[2], 1)
    assert np.array_equal(est, orig)


def test_tempered_likelihood_preserves_support():
    rng = np.random.default_rng(42)
    a = rng.uniform(size=(20, 21))
    a[:, 4] = 0
    q = rng.uniform(size=(20, 12))
    out = adjust(a, q)
    assert np.array_equal(out[:, 12:], a[:, 12:])
    assert np.allclose(out.sum(1), a.sum(1))
    assert (out[:, 4] == 0).all()
    assert np.allclose(adjust(a, q, gain=0), a)
