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
