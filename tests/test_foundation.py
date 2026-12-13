"""Small explicit mixtures and competing assignments, no pretrained assets."""

from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf
from sklearn.ensemble import ExtraTreesClassifier

from experiments.foundation import decode, load, observe, revise
from experiments.foundation.candidates import inventory
from experiments.foundation.line import path
from experiments.foundation.wave import isolation, measure
from experiments.provenance import file_sha256
from scripts.foundation_fit import label, pack
from scripts.foundation_predict import copy_octaves
from symphony.score import Attack, Chair


def event(t, p, section, *, duration=0.28, source=50):
    return Attack(t, t + duration, p, Chair(section), 72, 0.83, 0.68, source)


def mix(file, *, bass=True):
    rate = 16000
    t = np.arange(rate) / rate
    phase = 2 * np.pi * 440 * np.exp2((36 - 69) / 12) * t
    envelope = (t >= 0.10) * (t < 0.64)
    vc = sum(0.08 * np.sin(h * phase) for h in (2, 4, 6, 8))
    # No fundamental at MIDI 36, even when the lower voice is playing.
    cb = sum(0.08 * np.sin(h * phase) for h in (3, 5, 7, 9)) if bass else 0
    sf.write(file, np.c_[vc + cb, vc + 0.4 * cb] * envelope[:, None], rate)
    return file


class Root:
    """Synthetic specialist for known roots in the tiny score fixture."""

    def __init__(self, pitch):
        self.pitch = pitch

    def predict(self, x):
        return (x[:, 0] == self.pitch).astype(float)


def test_missing_fundamental_and_even_harmonic_mask(tmp_path):
    upper = event(0.1, 48, 10)
    query = np.array([[0.10, 0.64, 36.0]])
    free = isolation(query, np.array([[0.10, 0.64, 48.0]]), 800)[0]
    assert np.mean(free[1::2]) < 0.1 < np.mean(free[::2])
    single = measure(mix(tmp_path / "vc.wav", bass=False), query, (upper,))
    paired = measure(mix(tmp_path / "pair.wav"), query, (upper,))
    assert single.shape == paired.shape == (1, 126)
    assert np.isfinite(paired).all()
    # Long-window higher odd harmonics respond to the lower source.
    assert paired[0, 63 + 15 + 1] > single[0, 63 + 15 + 1] + 0.5


def test_revise_preserves_players_and_marks_new_pitch_source(tmp_path):
    audio = mix(tmp_path / "pair.wav")
    notes = (event(0.1, 48, 10), event(0.1, 48, 3), event(0.15, 36, 7), event(0.4, 62, 8))
    model = {"standalone": (Root(48), Root(36))}
    result = revise(audio, notes, model)
    assert all(n in result for n in notes)
    new = [e for e in result if e.part == 11]
    assert len(new) == 1 and new[0].pitch == 36
    # Timpani already endorsed that pitch, so the new label can cite its observation.
    assert new[0].source == 50
    result, report = decode(observe(audio, notes[:2]), model, "standalone")
    bass = next(e for e in result if e.part == 11)
    assert bass.source == -1 and report["added"][0]["origin"] == "octave"
    assert bass.start == 0.1 and report["removed"] == []
    with pytest.raises(ValueError, match="five acoustic"):
        revise(audio, notes, model, views=())


def test_unison_and_only_unpitched_inputs_survive(tmp_path):
    audio = mix(tmp_path / "pair.wav")
    model = {"standalone": (Root(-1), Root(-1))}
    one = event(0.1, 48, 10)
    notes = (one, replace(one, chair=Chair(10, 2)), event(0.4, 65, 18))
    assert revise(audio, notes, model) == notes
    assert revise(audio, notes[2:], model) == notes[2:]
    assert revise(audio, [], model) == ()


def test_no_recursive_octave_generation_or_copying_duplicate_attacks():
    one = event(0.1, 72, 10)
    assert set(inventory((one,), ()).meta[:, 2]) == {48, 60, 72}
    bass = event(0.12, 60, 11)
    assert copy_octaves((one, bass)) == (one, bass)
    assert len(copy_octaves((one,))) == 2


def test_fast_repeats_are_not_one_sustain():
    notes = np.array(
        [[0, 0.10, 41], [0.03, 0.10, 41], [0.105, 0.195, 41], [0.20, 0.32, 43], [3, 3.2, 46]]
    )
    found = path(notes, np.array([0.5, 0.1, 0.4, 0.4, 0.35]), motion=0.1, touch=0.04, overlap=0.1)
    assert found.tolist() == [0, 2, 3, 4]
    assert not len(path(notes, np.full(5, -1.0), motion=0.1, touch=0.04, overlap=0.1))


def test_training_labels_match_separate_roles_and_never_repeat_one_vote():
    rows = inventory([event(0, 43, 10), event(0.15, 43, 10)], ())
    votes = label(rows, np.array([[0.08, 0.2, 43, 10], [0.071, 0.2, 43, 11]]))
    assert list(votes.sum(0)) == [1, 1]
    assert rows.meta[votes[:, 0], 0] == pytest.approx(0.15)


def test_portable_forest_roundtrip_and_digest(tmp_path):
    rng = np.random.default_rng(108)
    x = rng.normal(size=(1240, 7)).astype(np.float32)
    y = x[:, 0] > 0.25 * x[:, 4]
    clf = ExtraTreesClassifier(n_estimators=5, max_depth=17, random_state=10).fit(x, y)
    forest = pack(clf)
    arrays = {f"full.{k}.{name}": a for k in (0, 1) for name, a in vars(forest).items()}
    file = tmp_path / "model.npz"
    np.savez(file, format="foundation/1", variants=("full",), **arrays)
    checked = load(file, file_sha256(file))
    np.testing.assert_allclose(checked["full"][1].predict(x), clf.predict_proba(x)[:, 1])
    with pytest.raises(ValueError, match="Changed"):
        load(file, "0" * 64)
