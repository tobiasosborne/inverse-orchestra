import numpy as np
import pytest
import torch

from experiments.hammer.evidence import FPS, KEYS, PARTIALS, RATE, demodulate, features
from experiments.hammer.network import Hammer, detect, labels, note_array
from experiments.hammer.practice import exercise
from scripts.hammer_data import SEEDS
from scripts.hammer_fit import posterior, score


def test_demodulation_cancels_the_right_ring_and_exposes_a_phase_reset():
    t = np.arange(2 * RATE) / RATE
    phase = t * 2 * np.pi * 435.76
    y = np.cos(phase + np.pi * (t >= 1))
    z = demodulate(y, RATE, np.array([[435.76, 437.76, 9300.0]]))
    assert abs(z[:, 0, 2]).max() == 0
    sustained = z[7:40, 0]
    assert abs(np.diff(sustained[:, 0])).max() < 0.05
    assert abs(np.diff(sustained[:, 1])).mean() > 80
    assert abs(z[45, 0, 0] + z[55, 0, 0]) < 0.1
    z = np.ones((40, 1, 1), complex)
    z[20:] *= -1
    a, b = features(z, False), features(z, True)
    np.testing.assert_array_equal(a[:, :, 0], b[:, :, 0])
    assert a[20, 0, 1] == 0 and b[20, 0, 1] > 1


def test_exercises_and_splits_are_deterministic():
    assert len(set.union(*(set(v) for v in SEEDS.values()))) == sum(map(len, SEEDS.values()))
    first = exercise(3400)
    assert first == exercise(3400) and first != exercise(4200)
    assert {n[0] for n in first[0]} == {0, 1, 2}
    assert all(21 <= n[3] <= 108 and n[1] < n[2] for n in first[0])


def test_attack_peaks_do_not_consume_repeats_or_other_keys():
    prob = np.zeros((FPS, len(KEYS)))
    prob[[1, 2, 11], 40] = 0.85
    prob[2, 41] = 0.75
    hits = detect(prob, 0.75)
    notes = note_array(hits)
    assert len(hits) == 3 and score(notes, hits) == 1
    assert labels(len(prob), notes).sum() == 9
    assert detect(prob, 0.95).shape == (0, 3)
    with pytest.raises(ValueError):
        detect(prob * np.nan, 0.3)


def test_posterior_has_the_same_silent_context_as_an_interior_window():
    torch.set_num_threads(1)
    net = Hammer(8).eval()
    x = torch.rand(22, len(KEYS), 3 * PARTIALS)
    padded = torch.nn.functional.pad(x, (0, 0, 0, 0, 30, 30))
    p = posterior(net, x)
    assert p.shape == (22, 88)
    np.testing.assert_allclose(p, posterior(net, padded)[30:-30], atol=2e-6)
