"""Pitch-set sufficiency is not a test of part identity or complete doubling."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.provenance import begin_run, file_sha256, verify_run
from scripts import festival_voices as study


def test_identical_pitch_sets_can_hide_unison_and_wrong_parts():
    roles = np.zeros((4, 3, 128), bool)
    roles[0, 0, 69] = roles[1, 0, 69] = True
    roles[2, 1, 60] = True
    estimate = roles.copy()
    estimate[1, 0, 69] = False
    estimate[2, 1, 60] = False
    estimate[3, 1, 60] = True
    result = study.separate(estimate, roles)
    assert result["set"]["pitch_set_f1"] == 1
    assert result["joint"]["pitch_set_f1"] == pytest.approx(0.4)
    assert result["lost_to_unison_pooling"] == 1
    assert result["exact_voiced"] == 2
    assert result["silent_frames_with_calls"] == 0


def test_more_than_four_and_silence():
    rolls = np.zeros((4, 2, 128), bool)
    rolls[0, 0, 50:56] = True
    other = np.zeros_like(rolls)
    other[0, 1, 61] = True
    report = study.separate(other, rolls)
    assert report["missing_from_four_pitch_cap"] == 2
    assert report["silent_frames_with_calls"] == 1
    with pytest.raises(ValueError):
        study.separate(other[0], rolls[0])


def test_failure_scores_zero_against_the_frozen_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    waveform = Path("mix.wav")
    waveform.write_bytes(b"fixture")
    midi = Path("data/grading/5.mid")
    midi.parent.mkdir(parents=True)
    midi.write_bytes(b"proxy")
    monkeypatch.setitem(study.DIGESTS, 5, file_sha256(midi))
    case = Path("trial")
    dest = case / "chorus"
    record = begin_run(tmp_path, case, inputs=[waveform], outputs=[dest / "attempt.json"])
    dest.mkdir()
    study.store(dest / "attempt.json", {"failure": "interrupted", "audio": file_sha256(waveform)})
    pin = record.seal()
    gold = np.zeros((4, 2, 128), bool)
    gold[0, 0, 70] = True
    monkeypatch.setattr(study, "spectrum", lambda wav: np.ones((2, 128)))
    monkeypatch.setattr(study, "midi_roll", lambda p: gold.any(0))
    monkeypatch.setattr(study, "vocal_roll", lambda p: gold.any(0))
    monkeypatch.setattr(study, "split_proxy", lambda p, g: gold)
    monkeypatch.setattr(study, "warp", lambda x, y: np.arange(2))
    real = study.begin_run
    monkeypatch.setattr(
        study,
        "begin_run",
        lambda *a, **kw: real(*a, **(kw | {"inputs": [waveform, midi, case / "seal.json"]})),
    )
    report = Path("results")
    study.run(case, pin, waveform, dest, report)
    verification = report / "parts"
    verify_run(tmp_path, verification, file_sha256(verification / "seal.json"))
    values = json.loads((verification / "report.json").read_bytes())
    assert values["failure"] == "interrupted"
    assert values["zero_scores"] == dict.fromkeys(study.METHODS, 0.0)
    assert values["joint"]["expected"] == 1
    assert values["set"]["pitch_set_f1"] == 0
