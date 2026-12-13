"""Fixed-onset note values, no recording corpus or fitted model required."""

import json
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from experiments.gatescore import FORMAT, load, rewrite
from experiments.gatescore.acoustic import measure
from experiments.gatescore.values import options
from experiments.provenance import file_sha256
from scripts.chamber_reference import MidiNote
from scripts.gatescore_fit import fit, folds, table, targets
from scripts.gatescore_predict import fixed, readings, shuffle
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.transcribe import edition


def score(rows):
    attacks = []
    notes = []
    for j, (tick, duration, pitch, desk, contact) in enumerate(rows):
        offset = 0.08 + tick / 48
        attacks.append(Attack(offset, offset + contact, pitch, Chair(8, desk), 72, 0.9, 0.8))
        notes.append(Written(j, tick, tick + duration))
    return Score(
        (Bar(0, 96, 4, 4), Bar(96, 168, 3, 4)),
        ((0, 0.08), (96, 2.08), (168, 3.58)),
        tuple(attacks),
        tuple(notes),
    )


def model(weight):
    return {
        "format": FORMAT,
        **{name: weight for name in ("real", "real_wave", "prior", "contact", "wave")},
    }


def test_repeated_rests_and_reattacks_in_one_voice():
    source = score([(t, 12, 65, 1, 0.21) for t in (0, 24, 48, 72, 96)])
    edited = rewrite(source, model({"next": 2}))
    fixed(source, edited)
    assert [n.stop - n.start for n in edited.notes[:4]] == [12] * 4
    assert edited.attacks is source.attacks and edited.clock is source.clock


def test_sustain_across_meter_change_and_dotted_rhythm_roundtrip(tmp_path):
    source = score(
        [(0, 24, 66, 1, 0.72), (36, 12, 68, 1, 1.10), (108, 24, 69, 1, 0.46), (36, 24, 68, 2, 0.47)]
    )
    out = rewrite(source, model({"next": 4, "original": 0.5}))
    fixed(source, out)
    result = {n.attack: n for n in out.notes}
    assert result[0].stop == 36 and result[1].stop == 108
    assert result[3].stop == 60
    assert edition(out, tmp_path / "output")["written"] == 4


def test_candidate_stops_never_cross_a_repeated_key():
    source = score([(0, 6, 63, 1, 1.7), (12, 6, 63, 1, 0.2), (24, 6, 70, 1, 0.2)])
    bank = options(source)
    assert bank.length[bank.index == 0].max() == 12
    fixed(source, rewrite(source))
    empty = score([])
    assert rewrite(empty) is empty


def test_waveform_distinguishes_an_early_cut_on_the_same_pitch(tmp_path):
    source = score([(0, 24, 69, 1, 0.5), (48, 24, 69, 1, 0.5)])
    t = np.arange(36000) / 16000
    active = ((t > 0.08) & (t < 0.29)) | ((t > 1.08) & (t < 1.6))
    wave = tmp_path / "difference.wav"
    sf.write(wave, 0.4 * np.sin(2 * np.pi * 440 * t) * active, 16000)
    q = measure(wave, source)
    assert q.shape[0] == 2 and q[0, 30] < 0.05 and q[1, 30] > 0.95
    out = rewrite(source, model({"wave_inside": 1, "original": 0.01}), audio_path=wave)
    fixed(source, out)
    for _, draft in readings(source, model({"original": 1}), q):
        fixed(source, draft)


def test_control_permutation_keeps_each_duration_band():
    y = np.arange(100)
    q = shuffle(y[:, None], y * 1.0)[:, 0]
    assert sorted(q) == list(y) and not np.array_equal(q, y)
    assert np.array_equal(q // 20, y // 20)


def test_held_work_and_unique_literal_targets():
    names = ["waltz", "duo", "waltz", "suite"]
    for held, training in folds(names):
        assert all(names[j] != held for j in training)
        assert len(training) == len(names) - names.count(held)
    source = score([(0, 12, 65, 1, 0.21), (24, 24, 67, 1, 0.41), (48, 6, 66, 1, 0.18)])

    def note(p, a, d):
        return MidiNote(Chair(8), p, Fraction(a), Fraction(a) + d)

    ref = SimpleNamespace(
        notes=[
            note(65, 0, Fraction(1, 2)),
            note(67, 1, Fraction(61, 120)),
            note(66, 2, Fraction(1, 4)),
            note(66, 2, Fraction(1, 4)),
        ]
    )
    assert targets(source, ref).tolist() == [12, 0, 0]
    samples = table(source, np.array([12, 24, 6]))
    weights = fit([samples])
    assert np.isfinite(list(weights.values())).all()


def test_model_digest_and_empty_or_bad_features(tmp_path):
    source = score([(0, 12, 60, 1, 0.25)])
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model({"original": 1.0})))
    assert load(path, file_sha256(path))["format"] == FORMAT
    with pytest.raises(ValueError, match="Changed"):
        load(path, "0" * 64)
    for bad in ({"missing": 1.0}, {"original": np.nan}, {}):
        with pytest.raises(ValueError):
            rewrite(source, model(bad))
