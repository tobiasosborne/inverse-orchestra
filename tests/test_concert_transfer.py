"""Asset-free release, recovery, isolation and unchanged acoustic-event controls."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256
from scripts import concert_transfer as study
from scripts.concert_read import Panel, roster, sources
from symphony.score import Attack, Chair


def test_catalogue_and_grade_sources_are_absent_in_the_worker(monkeypatch):
    # The cache hashes the local acoustic weights on construction. Exercise
    # the real source declaration with the same cache directory but no bank.
    from scripts import movement_read

    cache = SimpleNamespace(path=lambda view, key: movement_read.CACHE / (view.name + key))
    monkeypatch.setattr(movement_read, "Views", lambda: cache)
    paths = sources()
    assert len(set(paths)) == len(paths)
    assert len(roster()) == 15
    assert "integrated" in roster() and roster()["cautious"]["desks"] == "fixed"
    assert not any(
        token in p
        for p in paths
        for token in ("andante", "reference", "grading", "/fetch.", "/concert_transfer.")
    )
    assert not any(
        Path(p).suffix in (".mid", ".csv", ".musicxml", ".wav", ".mp3", ".flac") for p in paths
    )
    assert {str(study.SOURCE), str(study.PROTOCOL)}.issubset({str(p) for p in study.inputs()})


def test_anonymous_pcm_retains_all_frames_and_both_channels(tmp_path):
    p = tmp_path / "named.flac"
    x = np.arange(4096, dtype=np.float32).reshape(-1, 2) / 5000
    with sf.SoundFile(p, "w", 44100, channels=2) as f:
        f.title = "A private label"
        f.write(x)
    stripped = tmp_path / "anonymous.wav"
    result = study.copy_audio(p, stripped)
    assert result["rate"] == 44100 and result["channels"] == 2
    assert result["frames"] == 2048
    assert np.array_equal(sf.read(p, dtype="float32")[0], sf.read(stripped, dtype="float32")[0])
    assert b"A private label" not in stripped.read_bytes()


def test_acquisition_gate_complete_and_unrepeatable_even_after_interruption(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = Path("test.json")
    src.write_text(json.dumps({"sources": ["https://local/first", "https://local/second"]}))
    monkeypatch.setattr(study, "SOURCE", src)
    monkeypatch.setattr(study, "sources", list)
    monkeypatch.setattr(study, "inputs", lambda: [src])
    monkeypatch.setattr(study, "runtime", lambda *a: {"synthetic": True})
    raw = io.BytesIO()
    sf.write(raw, np.arange(3000, dtype=np.float32) / 4000, 16000, format="FLAC")
    called = []

    def download(url, **kwargs):
        called.append(url)
        body = io.BytesIO(b"Not audio" if url.endswith("/first") else raw.getvalue())
        body.headers = {}
        return body

    monkeypatch.setattr(study, "urlopen", download)
    d = Path("archive")
    forecast = Path("first")
    locked = begin_run(
        tmp_path,
        d,
        inputs=[src],
        outputs=[d / p for p in study.FILES],
        settings={
            "environment": {"synthetic": True},
            "device": "cpu",
            "mounted": [],
            "readings": roster(),
            "primary": "integrated",
        },
    )
    with pytest.raises(ValueError):
        study.acquire(d, "0" * 64)
    assert not called
    acq = study.acquire(d, locked.freeze_digest)
    assert called == ["https://local/first", "https://local/second"]
    with pytest.raises(FileExistsError):
        study.acquire(d, locked.freeze_digest)

    def interrupted(wav, pred, workspace, config, key):
        pred.mkdir()
        (pred / "integrated").mkdir()
        study.store(
            pred / "integrated" / "attempt.json",
            {"method": "integrated", "audio": key, "failure": "preserved"},
        )
        raise RuntimeError("interrupted")

    monkeypatch.setattr(study, "worker", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        study.first(d, acq, forecast)
    with pytest.raises(FileExistsError):
        study.first(d, acq, forecast)
    seal = study.first(d, acq, forecast, partial=True)
    records = study.verify(forecast, seal)
    assert len(records) == 15 and records["integrated"] == "preserved"
    assert set(records.values()) == {"preserved", "RuntimeError"}
    with pytest.raises(ValueError, match="interrupted"):
        study.first(d, acq, forecast, partial=True)
    assert file_sha256(forecast / "seal.json") == seal


def test_alternate_readings_cannot_replace_the_main_attack_assignments():
    beat = np.arange(0.0, 13.0)
    clock = Clock(beat / 2, beat, np.array([0.0, 4.0, 8.0, 12.0]), ((4, 4),) * 3)
    events = tuple(
        Attack(i / 2, i / 2 + 0.24, 60 + i, Chair(8, 2), 88, 0.9, 0.8) for i in range(12)
    )
    main = SimpleNamespace(score=SimpleNamespace(attacks=events))
    panel = Panel(SimpleNamespace(draft=lambda name: main))
    panel.__dict__["cautious"] = (clock, {})
    reading = panel.draft("cautious-shorter")
    assert reading.score.attacks == events
    assert len(reading.score.notes) == len(events)
    assert reading.score.bars[0].meter == (4, 8)
    np.testing.assert_allclose(
        reading.score.time([n.start for n in reading.score.notes]), beat[:-1] / 2
    )
