"""Cross-performance synchronization uses no pitch ledger or score reference to align."""

from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from experiments.conductor import Clock
from experiments.performances.counts import reconcile, transfer
from experiments.performances.warp import FPS, RATE, Warp, align, audio, path, spectrum, unit
from scripts.performance_controls import assignments


def test_recover_nonlinear_warp_and_reject_bad_queries():
    rng = np.random.default_rng(44)
    x = unit(rng.random((600, 27)).astype(np.float32) ** 5)
    points = np.array([0, 192, 387, 599])
    other = np.array([0, 245, 371, 674])
    sample = np.rint(np.interp(np.arange(675), other, points)).astype(int)
    warp = align(x, x[sample])
    expected = np.interp(np.arange(600), points, other)
    observed = warp.map(np.arange(600) / FPS) * FPS
    assert np.quantile(abs(observed - expected), 0.95) < 1.2
    assert warp.summary()["gain"] > 0.4
    np.testing.assert_allclose(warp.inverse().map(observed / FPS), np.arange(600) / FPS, atol=1e-10)
    with pytest.raises(ValueError):
        warp.map(-0.01)
    with pytest.raises(ValueError):
        path(x, x[:100])


def _map(length):
    knots = np.linspace(0, length, length * FPS + 1)
    return Warp(knots, knots, np.full_like(knots, 0.8), np.full_like(knots, 0.3), 0.4)


def _clock():
    t = np.arange(0.0, 121.0, 2.0)
    return Clock(t, 2 * t, 2 * t, ((4, 4),) * (len(t) - 1))


def test_abstain_without_shared_audio_or_meter_and_keep_no_op_identity():
    a = _clock()
    w = _map(120)
    b = replace(a, meters=((2, 2),) * len(a.meters))
    assert "abstained" in reconcile(w, a, b)[2]
    x, y, report = reconcile(replace(w, offset_baseline=w.similarity), a, a)
    assert x is a and y is a and report["disputes"] == []
    x, y, report = reconcile(w, a, a)
    assert x is a and y is a and report["disputes"] == []
    assert transfer(w, a).meters == a.meters


def test_correct_three_for_two_disagreement_without_using_the_other_note_list():
    a = _clock()
    t = np.array([0.0, 40.0, 60.0, 120.0])
    q = np.array([0.0, 80.0, 140.0, 260.0])
    b = Clock(t, q, np.arange(0.0, 261.0, 4.0), ((4, 4),) * 65)
    left, right, report = reconcile(_map(120), a, b)
    assert left is a and report["disputes"][0]["trust"] == "left"
    assert len(right.meters) == len(a.meters)
    assert right.position(110) == pytest.approx(220.0)
    assert np.max(abs(a.position(a.times) - right.position(a.times))) < 0.75
    x, y, _ = reconcile(_map(120), b, a)
    np.testing.assert_allclose(x.position(a.times), right.position(a.times))
    assert y is a


def test_tuning_and_duration_independent_of_sample_blocking(tmp_path):
    sr = 24000
    t = np.arange(6 * sr + 777) / sr
    x = np.sin(2 * np.pi * t * 444.0)
    wav = tmp_path / "tone.wav"
    sf.write(wav, np.stack([x, x], axis=1), sr)
    y = audio(wav)
    assert abs(len(y) - len(t) * RATE / sr) <= 1
    features, cents = spectrum(y)
    assert np.isfinite(features).all() and abs(cents) < 40
    assert np.linalg.norm(features[len(features) // 2]) == pytest.approx(1.0, abs=1e-5)


def test_wrong_excerpt_controls_retain_query_and_never_repeat_a_pair(tmp_path):
    paths = []
    for i in range(12):
        path = tmp_path / f"{i}.wav"
        sf.write(path, np.zeros(300 + i), 8000)
        paths.append(path)
    jobs = list(assignments(paths))
    assert len(jobs) == 36
    assert len({frozenset((a, b)) for a, b, _ in jobs}) == len(jobs)
    for (a, b, ok), (c, d, sham) in zip(jobs[::2], jobs[1::2], strict=True):
        assert ok and not sham and a == c
        assert int(a.stem) // 4 == int(b.stem) // 4 != int(d.stem) // 4
