"""Small score-free fixtures for the paired solo listener and its rejection paths."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.bridge.sync import Match, synchronize, transpose
from experiments.bridge.voice import Evidence, merge, project, variants
from experiments.performances.warp import FPS, unit


def texture(seed):
    rng = np.random.default_rng(seed)
    x = rng.random((300, 228)).astype(np.float32) ** 12
    x[:, [0, 107, 120, 227]] = 0
    return unit(x)


def test_alignment_recovers_register_and_rejects_an_unrelated_performance():
    x = texture(5)
    y = transpose(x, 1)
    w, stats = synchronize(x, y)
    assert w.accepted and stats["transpose_right"] == -1
    assert w.reversed().transpose_right == 1
    np.testing.assert_array_equal(w.left, w.right)
    assert stats["covered_knot_fraction"] == 1
    assert w.coordinates(np.array([-1, 0, 60]))[1].tolist() == [0, 1, 0]
    bad, _ = synchronize(x, texture(7))
    assert not bad.accepted
    assert not bad.coordinates(np.arange(12))[1].any()
    with pytest.raises(ValueError):
        synchronize(x[:30], x[:31])


def test_register_edges_do_not_become_new_notes_and_chroma_does_wrap():
    block = np.zeros((2, 228))
    block[:, [107, 119, 227]] = 1
    moved = transpose(block, 1)
    assert np.count_nonzero(moved) == 2
    assert np.all(moved[:, 108] == 1)
    with pytest.raises(ValueError):
        transpose(block[:, :227], 1)
    y = np.eye(3)
    at = np.array([0, 0.5, 2]) / FPS
    np.testing.assert_allclose(project(y, at, -1), [[0, 0.5, 0], [0, 0, 1], [0, 0, 0]])
    np.testing.assert_allclose(project(y, at, 1), [[0, 0, 0], [1, 0.5, 0], [0, 0.5, 0]])
    with pytest.raises(ValueError):
        project(y, np.array([np.nan]), 0)


def fixture():
    x = np.array([[0, 0.1, 0.5], [1, 0.1, 0.75]], float)
    seconds = np.arange(3) / FPS
    a = Evidence(x, x, np.ones(3), np.ones_like(x), 3 / FPS)
    b = replace(a, score=1 - x, attack=1 - x)
    w = Match(seconds, seconds, np.array([0.0, 0.5, 1.0]), 0, True)
    return a, b, w


def test_exact_abstention_and_continuous_reliability():
    a, b, w = fixture()
    assert merge(a, b, replace(w, accepted=False), gate=False) is a
    assert merge(a, b, replace(w, trust=np.zeros(3))) is a
    assert merge(a, b, w, strength=0) is a
    z = merge(a, b, w)
    target = a.score + (0.5 - a.score) * w.trust
    np.testing.assert_allclose(z.score, target)
    np.testing.assert_allclose(z.attack, target)
    np.testing.assert_allclose(merge(a, b, w, strength=0.5).score, (z.score + a.score) * 0.5)
    with pytest.raises(ValueError):
        merge(a, b, w, strength=1.1)


def test_local_support_prevents_addition_but_allows_a_negative_vote():
    a, b, w = fixture()
    a = replace(a, support=np.zeros_like(a.support))
    controls = dict(variants(a, b, w))
    assert controls["single"] is a
    result = controls["paired"]
    assert result.score[0, 1] == a.score[0, 1]
    assert result.score[1, 2] < a.score[1, 2]
    assert controls["no_support"].score[0, 1] > a.score[0, 1]
    assert len(controls) == 8
