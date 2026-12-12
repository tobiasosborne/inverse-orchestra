import json

import numpy as np
import pytest

from scripts import hammer_external
from scripts.duet_data import sha
from scripts.hammer_adapt import additions, merge, select
from scripts.hammer_panel import select as choose_panel


def test_new_keys_preserve_repeated_notes_and_unisons():
    native = np.array([[1.0, 2.0, 60, 0], [1.0, 2.0, 61, 1]])
    hits = np.array([[1.03, 60, 0.998], [1.15, 60, 0.995], [1.03, 61, 0.96]])
    np.testing.assert_array_equal(additions(native, hits), hits[1:])
    assert merge(native, hits, 0.99)[:, 1].tolist() == [60, 60]
    assert merge(native, hits, 0.95)[:, 1].tolist() == [60, 60, 61]
    assert select([(native[:1], native, hits)])["add"] > 1


def test_catalogue_selection_uses_one_recording_per_work_and_balances_composers():
    rows = [
        {
            "id": str(j),
            "composer": "a" if j < 20 else "b",
            "catalog_name": str(j // 2),
            "ensemble": "Solo Piano",
            "seconds": "84",
        }
        for j in range(24)
    ]
    expected = choose_panel(rows)
    assert choose_panel(rows[::-1]) == expected
    assert len({r["work"] for r in expected.values()}) == len(expected) == 10
    assert sum(r["composer"] == "a" for r in expected.values()) == 8
    for r in rows:
        r["ensemble"] = "Solo Violin"
    assert choose_panel(rows) == {}


def test_piano_panel_keeps_reference_locked_on_missing_or_changed_predictions(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(hammer_external, "DEST", tmp_path)
    setup = {"panel": {"hash": {}}}
    monkeypatch.setattr(hammer_external, "state", lambda: setup)
    f = tmp_path / "freeze.json"
    f.write_text(json.dumps(setup))
    pred = tmp_path / "hash.npz"
    pred.write_bytes(b"estimate")
    file = tmp_path / "seal.json"
    file.write_text(json.dumps({"freeze": sha(f), "files": {"hash": sha(pred)}}))
    assert hammer_external.verify() == setup["panel"]
    pred.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Estimates changed"):
        hammer_external.verify()


def test_external_piano_grade_cannot_start_if_a_model_changes(monkeypatch, tmp_path):
    from scripts import hammer_external_grade as grader

    monkeypatch.setattr(grader, "ROOT", tmp_path)

    def rejected():
        raise ValueError("Changed inputs")

    monkeypatch.setattr(grader, "verify", rejected)
    monkeypatch.setattr(grader, "download", lambda *a: pytest.fail("Unexpected label request"))
    with pytest.raises(ValueError, match="Changed inputs"):
        grader.grade()
    assert not (tmp_path / "grading").exists()


def test_musicnet_panel_one_vote_per_score_and_all_seeds():
    from scripts.hammer_external_grade import aggregate, families, metrics

    truth = np.array([[0, 1, 55, 0], [1, 2, 60, 0]])
    hits = np.array([[0.09, 55, 1], [1.0, 60, 1], [1.02, 60, 1], [40, 60, 1]])
    result = metrics(truth, hits)
    assert result["100"]["f1"] == 0.8 and result["50"]["f1"] == 0.4
    groups = families()
    names = [k for keys in groups.values() for k in keys]
    assert len(set(names)) == len(names) == 39
    rows = []
    for i in range(2):
        scores = {n: {"100": {"f1": 0.0}} for n in names}
        if i == 0:
            scores[groups["one-pretrained"][0]]["100"]["f1"] = 1
        rows.append({"id": str(i), "composer": "a", "scores": scores})
    summary = aggregate(rows, "100")
    assert summary["comparisons"]["one"]["delta"] == pytest.approx(1 / 6)


def test_tuning_intervention_modifies_frequency_without_changing_stretch():
    from scripts.hammer_tuning import adjust

    hz = np.array([[440, 881, 1325], [330, 661, 994]])
    up = adjust(hz, 10, 20, 1)
    down = adjust(hz, 10, 20, -1)
    np.testing.assert_allclose(up * down, hz**2)
    np.testing.assert_allclose(up[:, 1] / up[:, 0], hz[:, 1] / hz[:, 0])
    assert np.all(up > hz)
    np.testing.assert_array_equal(adjust(hz, 10, 10, 1), hz)


def test_confirmation_compares_same_works_and_thresholds(monkeypatch, tmp_path):
    from scripts import tuning_test as study

    entries = []
    assert len(study.methods()) == 42
    for i in ("1", "2"):
        scores = {method: {"f1": 0.0} for method in study.methods()}
        for name in study.GROUPS["all-pretrained"]:
            scores["tuned_" + name]["f1"] = float(i == "1")
        entries.append({"id": i, "scores": scores})
    result = study.summarize(entries)["all-pretrained"]
    assert result["paired"]["delta"] == 0.5
    assert result["paired"]["wins"] == 1
    assert result["paired"]["ties"] == 1
    monkeypatch.setattr(study, "DEST", tmp_path)
    monkeypatch.setattr(study, "download", lambda *a: pytest.fail("Unexpected label request"))
    with pytest.raises(FileNotFoundError):
        study.grade()
