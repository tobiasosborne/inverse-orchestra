"""Public fixtures for one-way fitting. No test corpus is needed."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from scripts.adaptation_round import items, verify_file
from strings.adaptation import SHARED, Adjustment, conditions, fit, mismatch, profile, solve
from strings.audio import Tone


def observed(i, pitch, model, masked=0):
    amp = profile(0, pitch, model)
    mask = np.arange(len(amp)) >= masked
    n = Tone(i, i, i + 0.5, pitch, 0.97, 0.8, 12 * i, 12 * (i + 1))
    n.description = {"mask": mask, "overtones": np.sqrt(amp)}
    return n


def test_fit_predicts_unseen_register_and_ignores_masked_partial():
    hidden = Adjustment(tilt=4.0)
    train = [observed(i, 55 + i % 5, hidden, 1) for i in range(24)]
    learned = fit(train, 0)
    assert 0 < learned.tilt < 4.1
    assert learned.support[0] == 0 and learned.residual[0] == 0
    validation = observed(0, 77, hidden)
    assert mismatch(validation, 0, learned) < mismatch(validation, 0, SHARED)
    assert learned == Adjustment(**json.loads(json.dumps(asdict(learned))))


def test_no_exposed_partial_no_update():
    records = [observed(i, 60, Adjustment(tilt=-2.0), 15) for i in range(8)]
    assert fit(records, 0) == SHARED
    assert mismatch(records[0], 0, SHARED) == 0


def test_controls_permute_adjustments_without_changing_shared_state():
    local = [Adjustment(tilt=i + 1) for i in range(4)]
    foreign = [Adjustment(tilt=i - 4) for i in range(4)]
    arms = conditions(4, local, foreign)
    assert arms["same"] == tuple(local)
    assert arms["other"] == tuple(foreign)
    assert arms["shared"] == (SHARED,) * 4
    assert set(arms["same"]) == set(arms["shuffled"])
    assert all(a != b for a, b in zip(arms["same"], arms["shuffled"]))


def test_same_pitch_different_player_identity():
    a, b = Adjustment(tilt=5), Adjustment(tilt=-5)
    voices = [observed(i, 68, p) for i, p in enumerate([a, b])]
    for n in voices:
        n.x, n.y = 0, 12
    probabilities = np.ones((2, 3))
    assert solve(voices, (0, 0), probabilities, (a, b)) == {0: 0, 1: 1}
    assert solve(voices, (0, 0), probabilities, (b, a)) == {0: 1, 1: 0}


def test_panel_disjointness_and_tamper_check(tmp_path):
    panel = items()
    assert len({rec["work"] for rec in panel}) == len(panel)
    assert len({rec[k]["sha256"] for rec in panel for k in ("fit", "test")}) == len(panel) * 2
    assert sorted(rec["other"] for rec in panel) == list(range(len(panel)))
    for rec in panel:
        assert rec["source"] != panel[rec["other"]]["source"]
        assert rec["fit"]["member"].split("-")[0] == rec["test"]["member"].split("-")[0]
    f = tmp_path / "prediction"
    f.write_text("replacement")
    with pytest.raises(ValueError, match="Digest mismatch"):
        verify_file(f, "0" * 64)
