"""Waveform-only checks on original signals with known phase and doubling."""

import numpy as np
import pytest
import soundfile as sf

from experiments.beating import NAMES, measure

RATE = 16000
PITCH = 69 + 12 * np.log2(330 / 440)


def tone(detuning=0, vibrato=0, *, rate=RATE, seconds=0.8):
    t = np.arange(round(rate * seconds)) / rate
    f = 330 * np.exp2((detuning + vibrato * np.sin(2 * np.pi * 6 * t)) / 1200)
    angle = np.cumsum(f * 2 * np.pi / rate)
    return sum(0.18 / (k**0.7) * np.sin(k * angle) for k in range(1, 11))


def test_phase_compensation_and_shared_interference(tmp_path):
    single = tone()
    vibrato = tone(vibrato=35)
    double = (tone(-9) + tone(9)) / 2
    file = tmp_path / "mix.wav"
    sf.write(file, np.r_[single, vibrato, double, single], RATE, subtype="FLOAT")
    notes = np.array([[0.08 + i * 0.8, 0.7 + i * 0.8, PITCH] for i in range(4)])
    x = measure(file, notes)
    assert x.shape == (len(notes), len(NAMES)) and len(NAMES) == len(set(NAMES))
    assert x.dtype == np.float32 and np.isfinite(x).all()
    f = dict(zip(NAMES, x.T, strict=True))
    assert f["raw_second"][1] > 0.05 and f["aligned_second"][1] < 0.02
    assert min(f["phase_lock"][:2]) > 0.95 and f["phase_lock"][2] < 0.3
    assert f["aligned_split"][2] == pytest.approx(18, abs=2)
    assert f["aligned_split"][0] == 0
    for name in (
        "beat_support",
        "window_support",
        "cross_harmonics",
        "residual_fraction",
        "paired_gain",
    ):
        assert f[name][2] > max(f[name][:2]) + 0.2
    np.testing.assert_allclose(measure(file, notes[::-1]), x[::-1], atol=2e-6)


def test_coincident_pitch_is_never_its_own_interferer(tmp_path):
    file = tmp_path / "octave.wav"
    sf.write(file, tone(), RATE)
    note = [0, 0.7, PITCH]
    matching = measure(file, [note, note])
    octave = measure(file, [note, [0, 0.7, PITCH + 12]])
    assert matching[0, NAMES.index("isolation")] > 0.99
    assert octave[0, NAMES.index("isolation")] < 0.85
    np.testing.assert_array_equal(matching[0], matching[1])


def test_tile_edges_stereo_and_extreme_pitch(tmp_path):
    rate = 22050
    file = tmp_path / "stereo.wav"
    mono = tone(rate=rate, seconds=13.0)
    sf.write(file, np.c_[mono, -mono], rate, subtype="FLOAT")
    x = measure(file, [[11.99, 13.0, PITCH], [12.0, 12.4, PITCH], [0, 0.2, 0], [12.999, 15, 127]])
    assert np.isfinite(x).all()
    assert min(x[:2, NAMES.index("phase_lock")]) > 0.96
    assert not x[-1].any()  # All partials above the analysis band.
    with pytest.raises(ValueError, match="outside"):
        measure(file, [[13.0, 13.2, 60]])


def test_silence_empty_invalid_and_nonfinite(tmp_path):
    file = tmp_path / "mix.wav"
    assert measure(file, np.empty((0, 3))).shape == (0, len(NAMES))
    sf.write(file, np.zeros(3000), RATE)
    assert not measure(file, [[0.01, 0.0101, 36], [0, 0.1, 95]]).any()
    for bad in ([1, 2, 3], [[0, 0, 60]], [[0, 1, -1]], [[0, np.inf, 60]], [[0, 1, 128]]):
        with pytest.raises(ValueError):
            measure(file, bad)
    sf.write(file, np.full(3000, np.nan), RATE, subtype="FLOAT")
    with pytest.raises(ValueError, match="Nonfinite"):
        measure(file, [[0, 0.1, 60]])
