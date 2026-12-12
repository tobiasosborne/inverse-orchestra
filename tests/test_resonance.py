"""Small analytic controls for shared harmonics and independent section scores."""

import numpy as np
import pytest
import soundfile as sf
from scipy.sparse import csr_matrix

from experiments.library.features import N_BANDS, H
from experiments.library.learn import compile_bank
from experiments.resonance import Calibration, Detector, calibrate, describe, predict
from experiments.resonance.observe import RATE, decompose, part_scores, unit
from experiments.resonance.readout import features, matrix, reconcile
from scripts.resonance_grade import top


@pytest.fixture
def toy_bank(tmp_path):
    path = tmp_path / "bank.npz"
    shape = np.zeros((128, 5, 2, len(H)))
    shape[..., 0] = 1
    noise = np.zeros((128, 5, 2, N_BANDS))
    controls = np.zeros((128, 5, 8))
    compile_bank(
        path,
        [
            ("Violin", {}, shape, noise, controls),
            ("Oboe", {}, np.roll(shape, 1, axis=-1), noise, controls),
        ],
    )
    return path


def test_calibration_only_reads_prefix(tmp_path):
    path = tmp_path / "sound.wav"
    t = np.arange(3 * RATE) / RATE
    x = 0.15 * np.sin(2 * np.pi * 440 * 2 ** (21 / 1200) * t)
    signal = np.column_stack([x, 1.5 * x])
    sf.write(path, signal, RATE)
    c = calibrate(path)
    assert c.cents == pytest.approx(21, abs=1.5)
    assert c.balance_db == pytest.approx(20 * np.log10(1.5), abs=0.01)
    signal[RATE:] = 0
    sf.write(path, signal, RATE)
    assert calibrate(path) == c
    sf.write(path, signal * 0, RATE)
    assert calibrate(path) == Calibration()


def test_shared_harmonic_subtraction():
    # The upper note's fundamental coincides with the lower one's second partial.
    kernel = csr_matrix([[1.0, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]])
    templates = unit(np.array([[1.0, 0.3], [0.6, 1.0]]))
    mixture = np.array([[1, 0.7], [0.9, 0.21], [1.0, 0]])
    residual, own, gains = decompose(mixture, kernel, templates, np.array([[1, 1], [1, 0]]))
    lower = (kernel @ residual)[:2] + own[0, :, None] * gains[0]
    assert lower[0, 0] == pytest.approx(1, abs=0.01)
    assert lower[1, 0] == pytest.approx(0.30, abs=0.025)
    assert lower[1, 1] == pytest.approx(0.21, abs=0.001)
    assert gains[1, 1] == 0


def test_pair_can_help_only_with_independent_evidence():
    models = np.zeros((1, 3, 3, 2, 2))
    models[:, 0, :, :, 0] = 1
    models[:, 1, :, :, 1] = 1
    mixture = np.array([[1.0, 0.85]])
    z = part_scores(models, mixture, mixture, mixture)
    assert z[0, 0, 14] > 0.3 and z[0, 1, 14] > 0.3
    assert z[0, 2, 14] == 0
    models[:, 1] = models[:, 0]
    assert np.max(part_scores(models, mixture, mixture, mixture)[..., 14]) < 1e-5


@pytest.mark.parametrize("stereo", [False, True])
def test_waveform_rows_and_missing_voice(tmp_path, toy_bank, stereo):
    path = tmp_path / "untitled.wav"
    t = np.arange(2 * RATE) / RATE
    x = 0.2 * np.sin(t * 440 * 2 * np.pi)
    sf.write(path, np.column_stack([x, 0.5 * x]) if stereo else x, RATE)
    m = np.array([[1.1, 1.5, 69], [0.2, 0.7, 69], [0.2, 0.7, 69]])
    e = describe(path, m, bank=toy_bank, calibration=Calibration())
    assert np.array_equal(e.notes, m)
    assert e.body.shape == (3, 108) and e.section.shape == (3, 12, 16)
    assert np.all(e.section[:, 8, 9] > 0.98)
    assert np.all(e.section[:, 1, 9] < 0.05)
    assert not e.section[:, 7, :13].any()
    assert np.array_equal(e.section[1], e.section[2])
    if stereo:
        assert e.body[0, 8] < -0.5
    else:
        assert e.body[0, 8] == pytest.approx(0, abs=1e-6)
    detector = Detector(np.ones(3), np.ones((3, 12)) * 0.2, np.ones((3, 12)) * 0.1)
    parts = features(e, detector)
    x, _ = matrix(parts, "plain")
    assert x.shape == (3, 12, 118)
    # No pretrained weights needed for testing the portable readout's shape and range veto.
    weights = tmp_path / "neutral.npz"
    np.savez(
        weights,
        kind="wave",
        mean=np.zeros(118),
        scale=np.ones(118),
        w1=np.zeros((1, 118, 2)),
        b1=np.ones((1, 2)),
        w2=np.zeros((1, 2)),
        b2=np.zeros(1),
    )
    out = predict(e, weights)
    assert out.shape == (3, 12)
    assert (out[:, 8] == 0.5).all() and (out[:, 11] == 0).all()
    assert np.array_equal(out, predict(e, weights, detector=detector))


def test_guard_and_doubling_top_two():
    p = np.zeros((2, 12))
    p[:, 0] = 0.6
    p[:, 1] = 0.4
    q = np.zeros_like(p)
    q[:, 1] = 0.65
    q[:, 0] = [0.5, 0.1]
    q[:, 7] = 1
    guard = reconcile(p, q, conservative=True)
    assert np.array_equal(guard[0], p[0])
    assert guard[1].argmax() == 1 and guard[1, 7] == 0
    target = (p > 0).astype(float)
    target[1, 0] = 0
    assert top(target, guard, p).tolist() == [2, 2, 1, 1, 1, 1, 1, 0]


def test_empty_and_invalid_queries():
    blank = describe("unused.wav", np.empty((0, 3)), calibration=Calibration())
    assert not len(blank.body)
    for bad in ([[1, 0, 66]], [[0, 1, np.nan]], [[0, 1, 128]], [[0, 1]]):
        with pytest.raises(ValueError):
            describe("unused.wav", bad)
