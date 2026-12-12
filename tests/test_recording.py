import numpy as np
import pytest

from experiments.recording import separate
from experiments.solo import loss


@pytest.mark.parametrize("rate", [16000, 44100])
def test_capture_residual_cannot_excuse_a_wrong_pitch_or_late_attack(rate):
    t = np.arange(rate) / rate
    env = np.clip((t - 0.18) * 200, 0, 1) * np.clip((0.8 - t) * 20, 0, 1)
    clean = 0.15 * env * np.sin(2 * np.pi * 440 * t)
    recorded = clean + np.random.default_rng(42).normal(0, 0.001, len(t))
    recorded[[rate // 10, rate // 2]] += 0.6
    frozen = recorded.copy()
    result = separate(recorded, rate)
    np.testing.assert_array_equal(recorded, frozen)
    np.testing.assert_allclose(result.performance + result.residual, recorded, atol=1e-14)
    assert result.quiet_frames >= 12
    assert len(result.bursts) == 2
    assert not result.performance.flags.writeable
    fit = loss(result.performance, clean)["objective"]
    assert fit < loss(result.performance, recorded)["objective"]
    for wrong in [
        np.roll(clean, round(0.1 * rate)),
        0.15 * env * np.sin(2 * np.pi * 466 * t),
        np.zeros_like(t),
    ]:
        assert fit < loss(result.performance, wrong)["objective"]


def test_tonal_floor_is_not_removed():
    rate = 44100
    t = np.arange(rate) / rate
    # A quiet, sustained note can be over 30 dB below its neighbor.
    x = np.sin(2 * np.pi * 440 * t) * np.where(t < 0.5, 0.008, 1.0)
    result = separate(x, rate)
    assert result.quiet_frames < 12
    np.testing.assert_array_equal(x, result.performance)
    assert result.bursts == ()


def test_silence():
    x = np.zeros(16000)
    np.testing.assert_array_equal(separate(x, 16000).performance, x)
    with pytest.raises(ValueError):
        separate(np.zeros((16000, 2)), 16000)
