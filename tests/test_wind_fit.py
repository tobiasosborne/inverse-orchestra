import numpy as np

from experiments.wind import RATE, fit_voice, interpolate, timepoints, together


def test_timepoints_increase_and_profiles_are_not_samples():
    for sec in (0.12, 0.28, 0.4, 1.4):
        assert np.all(np.diff(timepoints(sec)) > 0)
    obs = np.array([[a, 0.35, 440] for a in [0.15, 0.6, 1.05, 1.5]])
    t = np.arange(2 * RATE) / RATE
    voice = fit_voice(0.25 * np.sin(t * 440 * 2 * np.pi), obs)
    shape, cents = interpolate(voice, 69)
    assert shape.shape == (19, 46)
    assert abs(cents) < 0.1
    assert shape[10, 0] > 0.98 and np.linalg.norm(shape[10, 1:]) < 0.01


def test_shared_attack_clock():
    rows = [np.array([[0.2 + i * 0.007], [0.6 + i * 0.007]]) for i in range(-2, 3)]
    result = together(rows)
    np.testing.assert_allclose(result[:, 0], np.arange(-2, 3) * 0.007, atol=1e-10)
    np.testing.assert_allclose(result[:, 1], 0, atol=1e-10)
