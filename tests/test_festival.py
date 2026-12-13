"""Restorable acquisition and tempo-control tests without recordings or checkpoints."""

import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from experiments.provenance import begin_run, verify_run
from scripts import festival as study
from scripts import movement_read
from scripts.festival_grade import assess, onsets
from scripts.festival_listen import ARMS, issue
from symphony.transcribe import edition
from tests.test_subdivision import conflicting


def test_public_sources_and_answers_are_unavailable_to_forecast(monkeypatch):
    empty = SimpleNamespace(path=lambda view, key: movement_read.CACHE / (view.name + key))
    monkeypatch.setattr(movement_read, "Views", lambda: empty)
    assert set(study.tracks()) == {1, 3, 5}
    assert len(ARMS) == 6 and ARMS[0] == "integrated"
    names = study.mounted()
    assert len(names) == len(set(names))
    assert "scripts/festival_listen.py" in names
    for p in names:
        assert not any(
            token in p
            for token in (
                "festival_grade",
                "grading",
                "reference",
                "choir",
                "benchmarks",
                "catalogue",
            )
        )
        assert Path(p).suffix not in (".mid", ".csv", ".musicxml", ".flac", ".mp3", ".wav")
    assert set(names) < set(study.inputs(1)) == set(study.inputs(3))


def test_interrupted_worker_cannot_be_rerun_or_silently_removed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("study.md")
    source.write_text("Test")
    folder = Path("original")
    dest = Path("first")
    monkeypatch.setattr(study, "inputs", lambda n: [str(source)])
    monkeypatch.setattr(study, "runtime", lambda *a: {"synthetic": True})
    monkeypatch.setattr(study, "tracks", lambda: {1: {"seconds": [0.5, 2], "sources": ["test"]}})

    def fake(links, folder):
        sf.write(folder / "source.bin", np.linspace(-0.2, 0.2, 16000), 16000, format="FLAC")
        return "example", []

    monkeypatch.setattr(study, "_download", fake)
    frozen = begin_run(
        tmp_path,
        folder,
        inputs=[source],
        outputs=[folder / p for p in study.ARTIFACTS],
        settings={
            "track": 1,
            "chorus": [],
            "readings": list(ARMS),
            "device": "cpu",
            "installed": {"synthetic": True},
        },
    )
    with pytest.raises(ValueError):
        study.acquire(folder, 3, frozen.freeze_digest)
    acq = study.acquire(folder, 1, frozen.freeze_digest)
    with pytest.raises(FileExistsError):
        study.acquire(folder, 1, frozen.freeze_digest)
    with pytest.raises(ValueError):
        study.copy(folder / "source.bin", tmp_path / "other.wav", [3, 5])

    def fail(*args):
        raise RuntimeError("simulate failed device binding")

    monkeypatch.setattr(study, "worker", fail)
    with pytest.raises(RuntimeError):
        study.read(folder, 1, acq, dest)
    with pytest.raises(FileExistsError):
        study.read(folder, 1, acq, dest)
    pin = study.read(folder, 1, acq, dest, partial=True)
    records = verify_run(tmp_path, dest, pin)
    assert sum(k.endswith("/attempt.json") for k in records) == len(ARMS)
    assert (
        "failed device"
        in json.loads((dest / "predictions/phase/attempt.json").read_bytes())["failure"]
    )
    with pytest.raises(ValueError):
        study.read(folder, 1, acq, dest, partial=True)


def test_elapsed_matching_distinguishes_density_and_origin():
    q = Fraction(1, 12)
    reference = [(0, 60), (0, 60), (q, 60), (2 * q, 63)]
    candidate = [(0, 60), (q, 60), (q, 63), (q * 3, 63)]
    assert onsets(reference, candidate)["matches"] == 3
    assert onsets(reference, candidate, tolerance=0)["matches"] == 2
    changed = [(t * 2 + 4, p) for t, p in reference]
    assert onsets(reference, changed)["matches"] == 0
    assert onsets(reference, changed, center=True, scale=Fraction(1, 2))["matches"] == 4


def test_are_all_editions_audited_against_a_frozen_pitch_ledger(tmp_path):
    score, _ = conflicting()
    folder = tmp_path / "score"
    edition(score, folder)
    ref = [(Fraction(n.start, 24), a.pitch) for n, a in score.rows()]
    rolls = {"aligned": np.zeros((48, 128), bool)}
    outcome = assess(folder, ref, rolls)
    assert outcome["elapsed"]["f1"] == 1 and outcome["frames"]["aligned"]["f1"] == 0
    (folder / "score.mid").write_bytes(b"incorrect")
    with pytest.raises((OSError, ValueError, EOFError)):
        assess(folder, ref, rolls)


def test_worker_registers_every_failed_reading(tmp_path):
    def fail(name):
        raise ValueError(f"{name} synthetic failure")

    issue(SimpleNamespace(draft=fail), tmp_path, "key")
    for name in ARMS:
        receipt = json.loads((tmp_path / name / "attempt.json").read_bytes())
        assert receipt["audio"] == "key" and "failure" in receipt
