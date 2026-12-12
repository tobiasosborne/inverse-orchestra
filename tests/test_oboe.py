import numpy as np
import pytest

from experiments.oboe import KINDS, RATE, H, errors, fit, frequency, measure, norm
from experiments.solo import HOP, SIZE, analyze, decode, level_match, pitch, refine, render, sparse
from scripts.oboe import folds
from scripts.solo import listening_page


def test_pitches_and_dynamics_held_out_together():
    p = np.repeat(np.arange(58, 93), 3)
    d = np.tile([-1, 0, 1], 35)
    tests = dict(folds(p, d))
    masks = [v for k, v in tests.items() if k.startswith("class_")]
    assert np.all(np.sum(masks, axis=0) == 1)
    for mask in masks:
        assert set(p[mask] % 12).isdisjoint(p[~mask] % 12)
        assert set(d[mask]) == {-1, 0, 1}
    assert max(p[tests["low"]]) < min(p[~tests["low"]])
    assert min(p[tests["high"]]) > max(p[~tests["high"]])
    assert set(d[tests["mf"]]) == {0}


@pytest.mark.parametrize("kind", KINDS)
def test_models_play_from_parameters(kind):
    p = np.arange(60, 77)
    d = p % 3 - 1
    amps = norm(1 / H[None, :] ** (1 + d[:, None] / 5))
    model = fit(p, d, amps, kind)
    out = model.predict([58, 64, 92], 0)
    assert out.shape == (3, len(H))
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1)
    assert np.all(out[-1, frequency(92) * H >= 15000] == 0)
    voice = model.play(63, 0, 0.2)
    assert voice.shape == (8820,) and np.linalg.norm(voice) > 0
    assert np.max(errors(p, amps, amps)) == 0


def test_player_fit_does_not_change_base():
    p = np.array([60, 68, 72])
    d = np.zeros(3)
    a = norm(np.ones((3, 16)))
    base = fit(p, d, a)
    old = base.weights.copy()
    local = fit(p, d, norm(a / H), prior=base)
    np.testing.assert_array_equal(old, base.weights)
    assert local.predict(68, 0)[0, 0] > base.predict(68, 0)[0, 0]


def test_solo_projection_and_verifiable_improvement():
    t = np.arange(RATE // 3) / RATE
    x = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.06 * np.cos(2 * np.pi * 880 * t)
    a = measure(x, 0.16, 440, 0.30)
    assert a[1] / a[0] == pytest.approx(0.2, abs=0.01)
    hz = pitch(x)
    assert np.median(hz) == pytest.approx(440, abs=2)
    assert len(hz) == len(x) // HOP + 1
    initial = analyze(x, hz, 5)
    c, y, history = refine(x, hz, 0.6 * initial, steps=2)
    np.testing.assert_array_equal(y, render(hz, c, len(x)))
    assert len(history) > 1
    assert np.all(np.diff([v["objective"] for v in history]) < 0)
    assert history[-1]["wave"] < 0.001


def test_sparse_replay_and_rms_matched_offline_page(tmp_path):
    x = np.random.default_rng(42).normal(size=RATE // 4)
    for n in (len(x), len(x) - 1):
        idx, c = sparse(x[:n], SIZE // 2 + 1)
        np.testing.assert_allclose(decode(idx, c, n), x[:n], atol=1e-12)
    levels = level_match([x, x / 5, -2 * x, x[::-1]])
    assert np.max(abs(levels)) <= 0.851
    rms = np.sqrt(np.mean(levels**2, axis=1))
    np.testing.assert_allclose(rms, rms[0])
    with pytest.raises(ValueError):
        level_match([x, x * 0])
    f = tmp_path / "test.html"
    listening_page(levels, f)
    assert "@@" not in f.read_text()
