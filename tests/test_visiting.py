"""Signal controls and release boundaries, without external assets or recordings."""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import freqz_sos

from experiments.visiting import Ensemble, Gesture, Hall, Profile, Recorder, perform
from experiments.visiting.catalogue import ANDANTE, DEV, LENGTH, PAIRS, RESERVED, TRAIN, intervals
from experiments.visiting.features import RATE, bands, descriptor, distance, normalized, tuning
from experiments.visiting.fit import balance
from experiments.visiting.model import GROUPS, average
from experiments.visiting.play import filter_row, place, post
from experiments.visiting.variants import controls


def test_separated_releases():
    released = list(intervals())
    assert len({(x, y, z) for x, y, z in released}) == 25
    assert len(list(intervals(True))) == 5
    for name in PAIRS:
        assert TRAIN[name] + 6 <= DEV[name][0] < DEV[name][1] <= RESERVED[name][0] - 6
        times = [s for p, t, s in released if p == "aria" and t == name]
        assert times == list(range(*RESERVED[name], LENGTH))
    assert min(np.diff(ANDANTE)) > LENGTH


def test_gain_invariance_and_frequency_grid():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(RATE * 12, 2)).astype(np.float32)
    assert bands(x.mean(1)).shape == (149, 28)
    a = descriptor(x)
    b = descriptor(2.0 * x)
    metrics = distance(a, b)
    assert metrics["bands"] < 1e-8
    assert metrics["dynamics"] < 1e-8
    assert np.all(normalized(np.zeros((10, 28))) == -60)
    with pytest.raises(ValueError):
        descriptor(x[:, 0])


def test_scalar_tuning_and_shelves():
    t = np.arange(RATE * 3) / RATE
    phase = t * 2 * np.pi * 440 * 2 ** (13 / 1200)
    offset, strength = tuning(np.sin(phase) + 0.35 * np.sin(phase * 2))
    assert offset == pytest.approx(13, abs=0.5) and strength > 0.998
    for kind, db in (("low", [6, 3, 0]), ("high", [0, 3, 6]), ("peak", [0, 6, 0])):
        z = freqz_sos(filter_row(1260, 6, kind)[None], worN=np.array([0, 1260, 11999]), fs=RATE)[1]
        np.testing.assert_allclose(20 * np.log10(abs(z)), db, atol=0.001)


def test_portable_controls_reject_additional_data(tmp_path):
    p = Profile(Ensemble(Gesture(9, 0.93, 0.52)), Hall(2.2, 0.6), Recorder(air_db=-2, side=0.1))
    file = tmp_path / "profile.json"
    p.save(file)
    assert Profile.load(file) == p
    assert file.stat().st_size < 1200
    data = json.loads(file.read_text())
    data["ensemble"]["events"] = [1, 2]
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        Profile.load(file)
    with pytest.raises(ValueError):
        replace(p.recorder, bass_db=float("nan"))
    with pytest.raises(ValueError):
        replace(p.ensemble, balance_db=(0.0, 1.0))


def test_performance_and_recording_chain_are_separable():
    a = Profile(Ensemble(Gesture(9, 0.95, 0.48)), Hall(2.2, 0.6), Recorder(air_db=-2, side=0.1))
    b = Profile()
    variants = controls(a, b, b)
    assert len(variants) == 15 and variants["full"] == a
    assert variants["shared"] == average(b, a)
    assert variants["other_players"] == replace(a, ensemble=b.ensemble)
    assert variants["other_studio"] == replace(b, ensemble=a.ensemble)
    assert variants["no_hall"].hall.late == 0
    y = np.zeros((len(GROUPS), RATE, 2), np.float32)
    place(y[1], np.ones(1000), 720, -0.7)
    assert np.std(y[1, :, 0]) > np.std(y[1, :, 1])
    wide = post(y[1], Recorder())
    narrow = post(y[1], Recorder(side=0.0))
    np.testing.assert_allclose(narrow[:, 0], narrow[:, 1])
    np.testing.assert_allclose(narrow.mean(1), wide.mean(1), atol=1e-7)
    full = perform(y, b)
    assert np.std(full[RATE // 2 :]) > 1e-6
    assert np.array_equal(full, perform(y, b))
    assert np.max(abs(perform(y, Profile(hall=Hall(late=0)))[RATE // 2 :])) < 1e-5


def test_analytic_fit_tracks_a_broad_filter():
    x = np.random.default_rng(7).normal(size=(RATE * 5, 2)).astype(np.float32)
    tracks = np.zeros((len(GROUPS), len(x), 2), np.float32)
    tracks[0] = x
    target = post(x, Recorder(bass_db=5.0, air_db=-6.0, presence_db=2.0))
    _, estimate = balance(tracks, target, 0.6, False)
    assert estimate.bass_db > 2 and estimate.air_db < -3
    truth = descriptor(target)
    control = distance(truth, descriptor(post(x, Recorder())))["bands"]
    improved = distance(truth, descriptor(post(x, estimate)))["bands"]
    assert improved < 0.3 * control
