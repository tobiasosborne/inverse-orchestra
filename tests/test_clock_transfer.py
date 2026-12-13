"""Small full lifecycle without external credentials, recordings or models."""

import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from experiments.conductor import Clock
from experiments.provenance import begin_run
from scripts import clock_transfer as trial
from scripts import live_acquire
from scripts.clock_grade import one
from scripts.clock_listen import READINGS, failed
from scripts.live_listen import dump, issue
from symphony.score import Attack, Chair


def test_new_catalogue_only_uses_the_named_ensembles():
    records = trial.panel()["recordings"]
    assert sum(r["seconds"] for r in records) == 8896
    assert len({r["work"] for r in records}) == 8
    assert len({r["audio"]["sha256"] for r in records}) == 21
    assert not {
        p
        for p in trial.mounts()
        if any(
            token in p
            for token in (
                "clock_grade",
                "grade",
                "clock_catalogue",
                "/fetch.",
                "reference",
                "grouper",
                "benchmarks",
            )
        )
    }
    assert not {r["id"] for r in records} & set(live_acquire.RECORDINGS)


def test_full_synthetic_round_and_reference_release(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    buf = io.BytesIO()
    sf.write(buf, np.zeros(44100), 44100, format="WAV")
    audio = buf.getvalue()
    key = hashlib.sha256(audio).hexdigest()
    csv = b"start_time,end_time,instrument,note,start_beat,end_beat,note_value\n0,11025,74,60,0,1,Quarter\n"
    blob = hashlib.sha1(f"blob {len(csv)}\0".encode() + csv, usedforsecurity=False).hexdigest()
    item = {
        "id": "original",
        "work": "synthetic",
        "seconds": 1,
        "audio": {"path": "a.wav", "sha256": key, "bytes": len(audio)},
        "labels": {"path": "b.csv", "git_blob": blob, "bytes": len(csv)},
    }
    panel = {"mirror": {"repository": "test", "revision": "xyz"}, "recordings": [item]}
    monkeypatch.setattr(trial, "panel", lambda: panel)
    monkeypatch.setattr(trial, "runtime", lambda *a: {"synthetic": True})
    monkeypatch.setattr(trial, "mounts", list)
    monkeypatch.setattr(trial, "all_inputs", lambda: ["fixture.py"])
    (tmp_path / "fixture.py").write_text("# test only")
    run = Path("first")
    lock = begin_run(
        tmp_path,
        run,
        inputs=["fixture.py"],
        outputs=[run / "started.json", run / "audio" / (key + ".wav")],
        output_dirs=[run / "predictions"],
        settings={
            "program": "clock-transfer/1",
            "runtime": {"synthetic": True},
            "files": [],
            "methods": list(READINGS),
            "device": "cpu",
        },
    )
    downloads = []

    def get(url, timeout):
        downloads.append(url)
        return io.BytesIO(audio if url.endswith("wav") else csv)

    monkeypatch.setattr(live_acquire, "urlopen", get)

    def worker(wav, key, dest, files, device):
        dest.mkdir(parents=True)
        a = Attack(0, 0.25, 60, Chair(8), 64, 1.0, 1.0)
        dump(dest / "attacks.json", {"attacks": [asdict(a)]})
        seed = Clock(np.array([0.0, 1.0]), np.array([0.0, 4.0]), np.array([0.0, 4.0]), ((4, 4),))
        for name in READINGS[:-1]:
            issue(dest, name, (a,), trial.file_sha256(dest / "attacks.json"), seed, {})
        failed(dest, "synthetic missing arm")

    monkeypatch.setattr(trial, "worker", worker)
    with pytest.raises(ValueError):
        trial.acquire(run, "0" * 64, "labels")
    assert not downloads
    trial.acquire(run, lock.freeze_digest, "audio")
    sig = trial.predict(run, lock.freeze_digest)
    assert trial.verify(run, sig)["ranked"] == 1
    assert len(downloads) == 1
    with pytest.raises(FileExistsError):
        trial.predict(run, lock.freeze_digest)
    trial.acquire(run, sig, "labels")
    assert len(downloads) == 2
    _, result = one((run, item))
    assert result["entrance"]["elapsed_pitch_onset"]["correct"] == 1
    assert result["ranked"]["elapsed_pitch_onset"]["reference"] == 1
    assert result["ranked"]["elapsed_pitch_onset"]["correct"] == 0
    record = run / "predictions" / key / "original.json"
    changed = json.loads(record.read_text())
    changed["attacks_sha256"] = "f" * 64
    record.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        trial.acquire(run, sig, "labels")
    assert len(downloads) == 2
