"""Asset-free checks for the measured instrument bank and independent grader."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.library import Library, Note, Player
from experiments.library.analysis import RATE, analyze, audit, condition
from experiments.library.features import N_BANDS, H, hz, norm
from experiments.library.learn import compile_bank, folds
from experiments.library.profile import ARMS, fit
from scripts.library_grade import classify, errors, summarize, verify
from scripts.library_listen import alternatives, score
from scripts.library_render import perform


@pytest.fixture
def bank(tmp_path):
    shape = np.zeros((128, 5, 2, len(H)), np.float32)
    shape[..., 0] = 1.0
    shape[:, :, 0, 1] = 2.0
    shape[:, :, 1, 1] = np.linspace(0.2, 0.8, 5)
    noise = np.full((128, 5, 2, N_BANDS), 0.01)
    controls = np.broadcast_to([0.06, 0.10, 7, 5.4, 12, 0.5, 0, 0], (128, 5, 8)).copy()
    controls[:, :, 6] = np.linspace(-7, 7, 5)
    path = tmp_path / "toy.npz"
    voices = [
        ("Violin", {"range": [55, 98], "pitches": [[57, 78], [69], [75]]}, shape, noise, controls),
        ("Oboe", {}, shape[:, :, :, ::-1] * 0.1 + shape, noise, controls),
    ]
    decay = controls.copy()
    decay[:, :, 7] = 55
    voices.append(("Violin/pizzicato", {}, shape, noise, decay))
    compile_bank(path, voices)
    return path


def test_precomputed_templates_and_controls(bank):
    lib = Library(bank, sample_rate=16000, a4_hz=442)
    assert lib.instruments == ("Violin", "Oboe")
    assert lib.metadata()["sha256"] == hashlib.sha256(bank.read_bytes()).hexdigest()
    assert lib.support("Violin", 69) == {44: 9, 80: 0, 116: 6}
    player = Player("Violin", detune_cents=25)
    freq, power = lib.template("Violin", 68.75, velocity=80, player=player)
    assert freq[0] == 442
    assert (freq < 16000 * 0.46).all()
    np.testing.assert_allclose(power[:2], [0.8, 0.2])
    np.testing.assert_allclose(power.sum(), 1)
    assert lib.template("Violin", 69, phase="attack")[1][1] > 0.75
    assert lib.template("Violin", 69, 44)[1][1] < lib.template("Violin", 69, 116)[1][1]
    tilted = replace(player, tilt_db_per_octave=4, harmonic_db=[-2, 1])
    assert lib.template("Violin", 68.75, player=tilted)[1][1] > 0.5
    with pytest.raises(ValueError):
        lib.template("Violin", 69, player=Player("Oboe"))
    with pytest.raises(ValueError):
        lib.template("Oboe", 69, pizzicato=True)
    with pytest.raises(ValueError):
        lib.template("Oboe", 127)


def test_dry_envelope_is_the_rendered_oscillator(bank):
    lib = Library(bank)
    player = Player("Violin", noise_scale=0, motion_scale=0)
    note = Note("I", 69, 0, 1)
    env = lib.trajectory(note, player)
    assert env.time_s[-1] == pytest.approx(1.10)
    assert np.all(env.f0_hz == 440)
    assert np.all(env.amplitudes[[0, -1]] == 0) and not env.noise_rms.any()
    np.testing.assert_allclose(
        norm(env.amplitudes[-12]) ** 2, lib.template("Violin", 69)[1], atol=1e-4
    )
    y = lib.tone(note, player)
    assert y.dtype == np.float32 and len(y) == round(1.10 * RATE)
    # No measured phase is needed to validate amplitudes.
    middle = y[RATE // 2 : RATE]
    peaks = np.abs(np.fft.rfft(middle))[[220, 440]]
    np.testing.assert_allclose(norm(peaks) ** 2, [0.8, 0.2], atol=0.001)
    crescendo = lib.trajectory(replace(note, velocity=44, end_velocity=116), player)
    assert np.linalg.norm(crescendo.amplitudes[93]) > np.linalg.norm(crescendo.amplitudes[20]) * 2
    quiet = lib.trajectory(replace(note, articulation="pizzicato"), player)
    assert np.linalg.norm(quiet.amplitudes[50]) < 0.1 * np.linalg.norm(env.amplitudes[50])


def test_replay_unisons_repeats_and_substitutions(bank):
    notes = [
        Note("I", 64, 0, 0.4),
        Note("II", 64, 0, 0.4),
        Note("I", 60, 0.4, 0.4, articulation="legato"),
        Note("II", 64, 0.4, 0.4),
        Note("I", 72, 0.8, 0.4, articulation="accent"),
        Note("II", 61, 0.8, 0.4, articulation="short"),
    ]
    players = {"I": Player("Violin"), "II": Player("Violin"), "empty": Player("Oboe")}
    original = Library(bank).render(notes, players, 2)
    replay = Library(bank).render(reversed(notes), players, 2)
    changed = Library(bank).render(notes, {**players, "I": Player("Oboe")}, 2)
    for name in players:
        assert np.array_equal(original[name], replay[name])
        assert np.array_equal(original[name], changed[name]) == (name != "I")
    assert not original["empty"].any()
    assert not np.array_equal(original["I"][:8000], original["II"][:8000])
    assert not np.array_equal(original["II"][:8000], original["II"][9600:17600])
    with pytest.raises(ValueError):
        Library(bank).render(notes, players, 1)
    with pytest.raises(ValueError):
        Library(bank).render(notes, {}, 2)


def test_scale_analysis_finds_quiet_missing_pitch():
    def tone(p):
        t = np.arange(round(0.60 * RATE)) / RATE
        phase = t * 2 * np.pi * hz(p + 0.14)
        return (0.85 * np.sin(phase) + 0.35 * np.sin(phase * 2)).astype(np.float32)

    gap = np.zeros(RATE // 4, dtype=np.float32)
    name = "toy.pp.A4B4.aiff"
    x = condition(np.concatenate([gap, tone(69), gap, 0.35 * tone(71), gap]), name)
    spans, p, measured = audit(x, name)
    assert p.tolist() == [69, 71]
    np.testing.assert_allclose(measured, [69.14, 71.14], atol=0.06)
    result = analyze(x[slice(*spans[0])], 69)
    np.testing.assert_allclose(result.shape[1, :2], norm(np.array([0.85, 0.35])), atol=0.02)
    assert result.noise[1].sum() < 0.03


def test_fold_isolation_and_profile_controls():
    p = np.tile(np.arange(56, 81), 6)
    d = np.repeat([-1, 0, 1], 50)
    for key, test in folds(p, d):
        assert test.any() and (~test).any()
        if key in ("pp", "mf", "ff"):
            assert not set(d[test]) & set(d[~test])
        else:
            assert not set(p[test]) & set(p[~test])
    shape = norm(np.power(H[None, :], -(1.4 - d[:, None] * 0.35)))
    shape = np.stack([shape, shape], axis=1)
    for arm in ARMS:
        model = fit(p, d, shape, arm)
        pred = model.predict(68, np.array([-1, 1]))
        assert pred.shape == (2, 2, len(H)) and np.isfinite(pred).all()
        np.testing.assert_allclose(np.linalg.norm(pred, axis=2), 1)
        if arm in ("mean", "no_dynamics"):
            np.testing.assert_allclose(pred[0], pred[1])
        else:
            assert pred[0, 1, 1] < pred[1, 1, 1]


def test_grader_is_phase_aware_and_identification_uses_mf():
    grid = np.zeros((2, 2, 128, 5, 2, 48))
    grid[0, ..., 0] = 1
    grid[1, ..., 1] = 1
    # Deliberately swap the forte spectra. Every classifier query should still use mf.
    grid[:, :, :, 4] = grid[::-1, :, :, 4].copy()
    obs = np.array([grid[0, 0, 64, 2], grid[1, 0, 68, 2]])
    pitch = np.array([64, 68])
    assert classify(grid, pitch, obs).tolist() == [[0, 1], [0, 1]]
    test = np.stack([obs, obs[::-1]])
    test[1, :, 0] = obs[:, 0]
    result = errors(pitch, obs, test)
    assert not result[0].any()
    np.testing.assert_allclose(result[1, :, [0, 2]], 0)
    np.testing.assert_allclose(result[1, :, 3], 2)
    report = summarize({"a": result, "b": result[:, :1]}, ["original", "swapped"])
    assert report["swapped"]["macro"]["sustain_squared"] == 2


def test_freeze_check_refuses_an_edited_prediction(tmp_path):
    f = tmp_path / "prediction.npz"
    f.write_bytes(b"first")
    sha = hashlib.sha256(b"first").hexdigest()
    receipt = {
        "files": {f.name: sha},
        "code": {},
        "sha256": hashlib.sha256(sha.encode()).hexdigest(),
    }
    (tmp_path / "freeze.json").write_text(json.dumps(receipt))
    assert verify(tmp_path) == receipt
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen file"):
        verify(tmp_path)


def test_original_session_and_standalone_json(bank):
    session = score()
    assert len(session["bars"]) == 17
    assert set(session["players"]) == {n["chair"] for n in session["notes"]}
    takes = alternatives(session)
    assert all(t["notes"] == session["notes"] for t in takes.values())
    chairs = {"Violin I", "Oboe"}
    for take in takes.values():
        take["players"] = {k: p for k, p in take["players"].items() if k in chairs}
        take["notes"] = [n for n in take["notes"] if n["chair"] in chairs][:3]
        take["seconds"] = 3
    original = takes["ensemble"]
    mix, stems = perform(Library(bank), original)
    assert np.array_equal(mix, perform(Library(bank), json.loads(json.dumps(original)))[0])
    assert mix.shape == (3 * RATE, 2)
    dry, before = perform(Library(bank), {**original, "room": 0})
    assert not np.array_equal(dry, mix)
    assert np.array_equal(before["Violin I"], stems["Violin I"])


@pytest.mark.parametrize("bad", [-1, 128, float("nan")])
def test_bad_controls_are_rejected(bad):
    with pytest.raises(ValueError):
        Note("I", bad, 0, 1)
    with pytest.raises(ValueError):
        Player("Oboe", noise_scale=bad)
