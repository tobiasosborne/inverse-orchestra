"""Small score-free fixtures for boundary discovery, evaluation and freeze integrity."""

import numpy as np
import pytest

from experiments.reattack import attack, listen, refine, release
from scripts import reattack_round as run
from scripts.duet_data import dump, sha
from scripts.reattack_fit import attack_labels, endings, folds
from scripts.reattack_grade import measure


class Classifier:
    """A transparent stand-in for a binary estimator with a known preferred region."""

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, x):
        p = np.asarray(self.probability(x), float)
        return np.column_stack([1 - p, p])


def fixture():
    fusion = np.array([[0.10, 0.99, 69, 1], [0.50, 0.95, 69, 0], [0.80, 0.95, 74, 1]])
    split = {
        "vn_maps": np.zeros((3, 100, 88), dtype=np.uint8),
        "pf_maps": np.zeros((3, 100, 88), dtype=np.uint8),
        "vn_weak": np.empty((0, 4)),
    }
    levels = np.zeros((2, 50, 88, 3), dtype=np.int8)
    end = Classifier(lambda x: 0.01 + 0.98 * (abs(x[:, 2] - 0.51) < 0.01))
    silent = Classifier(lambda x: np.zeros(len(x)))
    second = Classifier(lambda x: (x[:, 0] == 69 - 21) & (abs(x[:, 1] - 0.40) < 0.05))
    models = {
        "release": [(end, end), (end, end)],
        "mix": silent,
        "specialists": [silent, silent],
        "attack": second,
    }
    return models, fusion, split, levels


def test_crossfit_holds_out_entire_performances():
    data = [{"id": i, "room": room} for i in range(8) for room in range(3)]
    heard = []
    for training, held in folds(data):
        assert len(training) == 18 and len(held) == 6
        assert {r["id"] for r in training}.isdisjoint({r["id"] for r in held})
        heard.extend(held)
    assert heard == data


def test_duration_targets_are_actual_ends_and_match_one_to_one():
    _, fusion, split, levels = fixture()
    notes = fusion[[0, 2]]
    # The right endpoint is 150 ms from the estimated onset, 200 ms from the label.
    truth = np.array([[0.05, 0.25, 69, 1]])
    geom, full, labels = endings(notes, truth, split["vn_maps"], levels[1])
    assert len(labels) == len(release.GRID) + 2
    assert np.array_equal(geom, full[:, : geom.shape[1]])
    assert np.array_equal(labels, abs(geom[:, 2] - 0.15) < 0.050001)


def test_timing_handles_chord_and_gives_same_key_priority():
    notes = np.array([[0, 0.8, 60, 0], [0.02, 0.7, 64, 0], [0.1, 0.4, 75, 0], [0.25, 0.4, 60, 0]])
    gaps = release.gaps(notes)
    np.testing.assert_allclose(gaps[0, :3], [0.1, 0.25, 0.25])
    np.testing.assert_array_equal(gaps[0, 6:], [2, 2])
    lengths = np.tile(np.array([0.5, 0.9]), (4, 1))
    probabilities = np.tile(np.array([0.9, 0.85]), (4, 1))
    out = release.choose(notes, probabilities, lengths)
    # No averaging across two duration modes. End key 60 before its reattack.
    np.testing.assert_allclose(out[:, 1], [0.25, 0.52, 0.6, 0.75])


def test_attack_recovery_is_optional_and_respects_the_other_player():
    models, notes, split, levels = fixture()
    original = notes.copy()
    variants = run.predict(models, notes, split, levels, np.zeros(16000))
    np.testing.assert_array_equal(notes, original)
    np.testing.assert_array_equal(variants["events"], variants["mix"])
    assert np.isfinite(variants["events"]).all()
    recovered = variants["reattack"]
    assert recovered.shape == (4, 4)
    np.testing.assert_allclose(recovered[:, 0], [0.1, 0.5, 0.5, 0.8])
    assert recovered[:, 3].tolist() == [1, 0, 1, 1]
    assert recovered[0, 1] == 0.5
    assert np.all(recovered[:, 1] > recovered[:, 0])
    assert len(refine(models, np.empty((0, 4)))) == 0
    with pytest.raises(ValueError):
        refine(models, notes, recover=True)
    with pytest.raises(ValueError):
        refine(models, notes, s=split)
    with pytest.raises(ValueError):
        refine(models, np.array([[0.5, 0.5, 60, 1]]))


def test_acoustic_evidence_is_finite_on_silence_and_at_both_limits():
    audio = listen.spectrum(np.zeros(16000))
    x = listen.features(audio, np.array([0, 50]), np.array([54, 98]))
    assert len(x) == 2 and np.isfinite(x).all()
    with pytest.raises(ValueError):
        listen.spectrum(np.array([np.nan]))
    # A new pitch may coexist with a nearby attack. A same-key duplicate may not.
    new = attack.propose(
        np.array([8, 10, 12, 16]), np.array([60, 60, 72, 60]), np.array([0.4, 0.8, 0.7, 0.5]), 0.3
    )
    assert new[:, 2].tolist() == [60, 72, 60]
    assert attack_labels(np.array([9, 13, 16]), np.array([60, 60, 60]), new).tolist() == [
        True,
        False,
        True,
    ]


def test_pairs_and_spurious_splits_are_different_errors():
    truth = np.array([[0, 0.5, 64, 1], [0, 0.3, 64, 0], [0.5, 0.8, 64, 1], [1.1, 1.3, 64, 1]])
    estimate = np.array([[0, 0.5, 64, 1], [0, 0.9, 64, 0], [0.2, 0.3, 64, 1], [0.5, 0.8, 64, 1]])
    report = measure(truth, estimate)
    assert report["unisons"] == {"correct": 1, "reference": 1}
    assert report["boundaries"] == {"repeats": 1, "recovered": 1, "false_splits": 1}
    assert report["piano_release"]["f1"] == 0
    assert report["violin_release"]["f1"] == pytest.approx(2 / 3)
    assert measure(truth, estimate[:3])["boundaries"]["recovered"] == 0


def test_seal_binds_original_and_new_predictions(tmp_path, monkeypatch):
    folder = tmp_path / "dev"
    path = folder / "key.npz"
    freeze = {"inputs": ["key"]}
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "freeze", lambda role: freeze)
    monkeypatch.setattr(run, "folder", lambda role: tmp_path)
    dump(folder / "freeze.json", freeze)
    (tmp_path / "predictions").mkdir()
    values = np.array([[0, 0.4, 70, 1]])
    np.savez(tmp_path / "predictions" / path.name, fusion=values)
    np.savez(path, sha256="key", **{method: values for method in run.METHODS})
    dump(folder / "seal.json", {"freeze": sha(folder / "freeze.json"), "files": {"key": sha(path)}})
    run.verify("dev")
    with pytest.raises(FileExistsError):
        run.run("dev")
    np.savez(path, sha256="key", fusion=values)
    with pytest.raises(ValueError, match="Changed predictions"):
        run.verify("dev")
