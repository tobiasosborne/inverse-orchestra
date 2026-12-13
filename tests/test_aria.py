"""Small acoustic fixtures for register correction, coherence and melody isolation."""

import numpy as np
import pytest

from experiments.aria.parts import panels
from experiments.aria.register import restore
from experiments.aria.solo import infer
from experiments.aria.vibrato import motion
from experiments.lied.network import KEYS
from experiments.singing import FPS, PITCH_MIN, RATE


def test_slow_playback_is_inverted_on_both_axes_without_circular_aliases():
    raw = np.zeros((1 + 3 * KEYS, 2 * FPS), np.float32)
    raw[1 + 48 - PITCH_MIN, 10:22] = 1
    raw[1 + KEYS + 48 - PITCH_MIN, 10] = 0.9
    raw[KEYS, :] = 1
    result = restore(raw, -12, FPS)
    assert np.flatnonzero(result[0, 60 - PITCH_MIN]).tolist() == list(range(5, 11))
    assert result[1, 60 - PITCH_MIN, 5] == pytest.approx(0.9)
    assert np.sum(result[0, :12]) == 0
    assert np.sum(result[0]) == 6


def test_missing_stereo_or_duplicate_instrumental_attacks_do_not_create_more_votes():
    raw = {
        "instruments": np.array(["piano", "voice"]),
        "meta": np.array([[0.2, 0.6, 64], [0.2, 0.5, 64]]),
        "prob": np.array([[0.1, 0.9], [0.6, 0.4]]),
        "repair": np.ones(2),
    }
    empty = {"meta": np.empty((0, 3))}
    a = panels([raw], 25)
    b = panels([raw, empty], 25)
    assert np.allclose(a, b)
    assert a[1, 64 - PITCH_MIN, 8] == pytest.approx(0.9)
    assert not a[1, :, 20:].any()


def test_vibrato_requires_more_than_a_steady_harmonic_stack():
    t = np.arange(RATE * 2) / RATE
    phase = 2 * np.pi * 440 * t

    def response(trajectory):
        y = sum(np.sin(h * trajectory) / h**0.5 for h in range(1, 9))
        return motion(y.astype(np.float32), 2 * FPS)[69 - PITCH_MIN, 9:-9]

    steady = response(phase)
    moving = response(phase + 2.35 * np.sin(2 * np.pi * 5.7 * t))
    assert np.median(moving) > 0.03
    assert np.mean(moving) > 10 * np.mean(steady)
    assert not np.any(motion(np.zeros(RATE), FPS))


def test_coherent_evidence_forms_a_single_path_and_keeps_real_silence():
    seconds = 3.0
    length = int(FPS * seconds)
    raw = np.zeros((2, 2, KEYS, length), np.float32)
    parts = np.zeros((4, KEYS, length), np.float32)
    periodic = np.zeros((KEYS, length), np.float32)
    i = 61 - PITCH_MIN
    for a, b, note in ((8, 29, i), (29, 47, i + 3)):
        raw[:, 0, note, a:b] = 0.85
        raw[:, 1, note, a] = 0.85
        parts[:2, note, a:b] = 0.95
    name, pitch, events = next(infer(raw, parts, periodic, seconds, methods=("solo",)))
    assert name == "solo" and events[:, 2].tolist() == [61, 64]
    assert not pitch[:5].any() and not pitch[49:].any()
    assert not next(infer(raw, parts * 0, periodic, seconds, methods=("solo",)))[1].any()
    with pytest.raises(ValueError):
        next(infer(raw, parts, periodic, seconds + 1))
