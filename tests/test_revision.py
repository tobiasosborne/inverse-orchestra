"""Original, asset-free checks of discrete revision and its acoustic controls."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.fft import rfft

from experiments.conductor import Clock
from experiments.revision import fit_players, revise
from experiments.revision.calibration import Model, decide, learn
from experiments.revision.candidates import Edit
from experiments.revision.editor import DEFAULT_POLICY
from experiments.revision.loss import RATE, Scene, Settings, oscillator
from experiments.revision.matching import match
from experiments.revision.reattack import TIMES, Boundary, compare, split_at
from experiments.revision.tone import REGISTERS, Voice, generic
from experiments.revision.voices import learn as learn_section
from experiments.revision.voices import predict
from scripts.revision_train import folds, labels
from symphony.chamber import write_attacks
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Attack, Chair


def voice():
    return Voice(Chair(8, 1), 0.0, np.tile(generic(), (len(REGISTERS), 1)), 10)


def single():
    return Attack(0.081, 0.453, 72, Chair(8, 1), 80, 1.0, 1.0)


def example():
    t = np.arange(17) * 0.5
    clock = Clock(t, np.arange(17), np.arange(0, 17, 4), ((4, 4),) * 4)
    instrument = voice()
    y = np.zeros(8 * RATE, np.float32)
    notes = []
    for i, p in enumerate([77, 79, 81, 82, 83, 84, 86, 88]):
        n = Attack(i + 0.1, i + 0.8, p, instrument.chair, 74, 1.0, 1.0, i)
        a, z = oscillator(n, instrument, 0, len(y))
        y[a : a + len(z)] += 0.1 * z.real + 0.07 * z.imag
        notes.append(n if i != 6 else replace(n, pitch=p + 1, confidence=0.5))
    score, _ = write_attacks(tuple(notes), clock)
    return y, score, clock


def test_opening_is_independent_of_later_attacks_and_audio():
    y, s, _ = example()
    old = fit_players(y, s.attacks, 2.8)
    y[3 * RATE :] = 0
    other = tuple(replace(n, pitch=32) if n.start > 3 else n for n in s.attacks)
    assert old.as_dict() == fit_players(y, other, 2.8).as_dict()
    assert old.voices[0].examples > 0
    with pytest.raises(ValueError):
        fit_players(y, [], 2.8)


@pytest.mark.parametrize("start", [0.001, 0.0731, 0.49])
def test_local_cost_equals_reconstruction_even_at_an_audio_edge(start):
    y = np.random.default_rng(16).normal(0, 0.03, RATE // 2).astype(np.float32)
    scene = Scene(y)
    note = replace(single(), start=start, end=start + 0.12)
    estimate = scene.offer(note, voice())
    render = estimate.rendered
    duration = slice(render.start, render.start + len(render.waveform))
    scale = float(y[duration] @ y[duration])
    a, b = scene.total()
    render.add(scene, 1)
    c, d = scene.total()
    assert (c - a) / scale == pytest.approx(estimate.wave, abs=1e-5)
    assert np.mean(np.subtract(d, b)) / scale == pytest.approx(estimate.spectral, abs=1e-5)
    render.add(scene, -1)
    assert not np.any(scene.rendered)
    assert not any(np.any(v.power) for v in scene.spectra)


def test_power_averages_quadratures_without_leaking_the_target():
    y = np.zeros(RATE, np.float32)
    scene = Scene(y)
    start, z = oscillator(single(), voice(), 0, len(y))
    for scale in scene.spectra:
        ix, power = scale.patch(start, z)
        full = np.zeros_like(scale.power)
        full[ix] = power
        direct = []
        for signal in (z.real, z.imag):
            audio = y.copy()
            audio[start : start + len(z)] = signal
            hop = scale.n // 2
            frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, hop), scale.n)[::hop]
            direct.append(abs(rfft(frames * scale.window, axis=1).ravel()) ** 2)
        measured = np.mean(direct, axis=0)
        np.testing.assert_allclose(full, measured, atol=1.1e-6 * measured.max(), rtol=2e-6)


def test_single_substitution_and_no_audio_input_at_replay(tmp_path):
    y, score, clock = example()
    snapshot = score.ledger()
    flags = {"observed": np.ones((len(score.attacks), 3), bool)}
    result = revise(score, y, flags, clock=clock)
    assert len(result.selected) == 1
    assert result.proposals[result.selected[0]].kind == "pitch"
    assert score.attacks[6].pitch == 87
    assert result.score.attacks[6].pitch == 86
    assert score.ledger() == snapshot
    assert result.score.clock == score.clock
    assert result.score.attacks[:4] == score.attacks[:4]
    before, after = result.audition()
    assert np.sum((y - after) ** 2) < np.sum((y - before) ** 2)
    y[:] = 0
    np.testing.assert_array_equal(result.audition()[1], after)
    audit_musicxml(result.score, write_musicxml(result.score, tmp_path / "score.musicxml"))
    audit_midi(result.score, write_midi(result.score, tmp_path / "score.mid"))


def test_disjoint_control_budget_matches_each_class():
    notes = tuple(replace(single(), start=float(i), end=i + 0.25) for i in range(5))
    edits = tuple(Edit("add", (), (n,), 0.0, 0.0, 0.0, False, 0, 0) for n in notes[:3])
    edits += tuple(Edit("drop", (j,), (), 0.0, 0.0, 0.0, False, 0, 0) for j in (2, 3, 4))
    indices = match(notes, edits, (0, 1, 4), [0.2, 0.8, 0.9, 0.1, 0.3, 1.0])
    assert indices == (1, 2, 5)


def test_masked_harmonic_reset_distinguishes_a_smooth_ramp():
    base = np.sin(2 * np.pi * 440 * TIMES)
    note = replace(single(), pitch=69)
    ramp = compare(base * (1 + 6 * TIMES), note, voice())
    restart = compare(base * np.tanh(TIMES / 0.006), note, voice())
    for name in ("signed", "power"):
        assert ramp[name][0] < ramp[name][1]
        assert restart[name][1] < restart[name][0]
    _, score, _ = example()
    n = score.attacks[4]
    events = split_at(score, [Boundary(4, 4.4)], [0], [0.83])
    assert len(events) == len(score.attacks) + 1
    assert events[4].start == n.start and events[5].end == n.end
    assert events[4].end == events[5].start == 4.4
    assert events[5].source == -1


def test_disjoint_folds_exclude_every_arrangement():
    records = [
        {"work": k, "files": [{"sha256": str(i)}]} for i, k in enumerate(("a", "b", "a", "c"))
    ]
    grouped = list(folds(records))
    assert len(grouped) == 3
    targets, training = next((x, y) for x, y in grouped if "0" in x)
    assert targets == ["0", "2"]
    assert {r["work"] for r in training} == {"b", "c"}


def test_native_priority_and_fixed_cardinality():
    _y, score, _ = example()
    proposals = [
        {"pitch": 72, "start": 0.1, "source": -1},
        {"pitch": 72, "start": 0.13, "source": 0},
    ]
    np.testing.assert_array_equal(labels(proposals, [replace(single(), start=0.1)]), [0, 1])
    notes = (*score.attacks, replace(single(), start=5.0, end=5.1, source=-1))
    p = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.18, 0.81, 0.9])
    primary = decide(score, notes, p)
    assert primary.drop == (6,) and primary.add == (8,)
    other = decide(score, notes, 1 - p, match=primary)
    assert other.drop == (7,) and other.add == (8,)


def test_portable_calibrator_and_section_likelihood(tmp_path):
    x = np.arange(12, dtype=float).reshape(-1, 1)
    y = (x[:, 0] >= 6).astype(int)
    model = learn(x, y, "detector")
    path = tmp_path / "model.npz"
    model.save(path)
    restored = Model.load(path)
    assert np.all(np.diff(restored.score(x, None)) > 0)
    row = np.array([[[-1.0], [1.0], [1.0]]] * 8)
    target = np.array([[False, True, True]] * 8)
    scale, w = learn_section([(row, target)])
    p = predict(row, scale, w)
    assert p[0, 1] > p[0, 0]
    np.testing.assert_allclose(p.sum(1), 1)
    with pytest.raises(ValueError):
        Settings(signed_weight=2)
    assert DEFAULT_POLICY.add > DEFAULT_POLICY.drop


def test_polarity_reversal_changes_phase_but_keeps_fitted_score():
    n = single()
    x = np.zeros(RATE, np.float32)
    i, z = oscillator(n, voice(), 0, len(x))
    x[i : i + len(z)] = z.real
    fitted = [Scene(v).offer(n, voice()) for v in (x, -x)]
    assert fitted[0].cost == pytest.approx(fitted[1].cost, abs=2e-6)
    assert abs(fitted[0].rendered.phase - fitted[1].rendered.phase) == pytest.approx(
        np.pi, abs=1e-5
    )
    fixed = Settings(signed_weight=1, fitted_phase=False, detune=(0,))
    assert Scene(x, fixed).offer(n, voice()).cost < Scene(-x, fixed).offer(n, voice()).cost


def test_work_resampling_accounts_for_tied_scores():
    from sklearn.metrics import average_precision_score

    from scripts.revision_summary import resample

    labels = np.array([1, 0, 1, 1, 0, 0])
    scores = np.array([0.5, 0.5, 0.5, 0.9, 0.8, 0.2])
    weights = np.array([[2, 2, 2, 1, 1, 1], [0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    result = resample(labels, scores, weights)
    expected = [average_precision_score(labels, scores, sample_weight=w) for w in weights]
    np.testing.assert_allclose(result, expected)
