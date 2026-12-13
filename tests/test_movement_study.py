import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import movement_study as study
from symphony.score import Attack, Bar, Chair, Score, Written


def excerpt():
    return Score(
        (Bar(0, 96, 4, 4),),
        ((0, 0.0), (96, 2.0)),
        (Attack(0.1, 0.45, 72, Chair(8), 65, 0.9, 0.9),),
        (Written(0, 0, 24),),
    )


def test_prepare_with_an_unavailable_alternative_keeps_real_scores(tmp_path, monkeypatch):
    def draft(key):
        if key == "alternative":
            raise ValueError("unavailable")
        return SimpleNamespace(score=excerpt(), report={"choice": key})

    dummy = SimpleNamespace(
        evidence=SimpleNamespace(audit={"event": 1}), draft=draft, conventions=list
    )
    monkeypatch.setattr(study, "analyze", lambda *a, **kw: dummy)
    monkeypatch.setattr(study, "sources", list)
    monkeypatch.setattr(
        study, "Views", lambda: SimpleNamespace(path=lambda v, h: tmp_path / "absent")
    )
    monkeypatch.setattr(study.subprocess, "check_output", lambda *a, **kw: "a" * 40)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(study, "__file__", str(tmp_path / "study.py"))
    Path("study.py").write_text("pass")
    wave = Path("mix.wav")
    wave.write_bytes(b"fixture")
    out = Path("study")
    seal = study.transcribe(wave, out, all_readings=True)
    with pytest.raises(FileExistsError):
        study.transcribe(wave, out)
    with pytest.raises(ValueError, match="No successful"):
        study.load_reading(out, seal, "alternative")
    ledger, _ = study.load_reading(out, seal, study.PRIMARY)
    dest = Path("published")
    report = study.build(ledger, dest, pdf=False, playback=False)
    assert report["parts"] == 1 and report["written_attacks"] == 1
    assert json.loads((dest / "report.json").read_text()) == report
    ledger.write_text("changed")
    with pytest.raises(ValueError, match="Changed first predictions"):
        study.load_reading(out, seal, study.PRIMARY)
