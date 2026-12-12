import csv
import json

import pytest

from experiments.provenance import begin_run
from scripts.symphony_round import ARMS, verify
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.transcribe import edition


def score():
    return Score(
        (Bar(0, 72, 6, 8), Bar(72, 144, 3, 4)),
        ((0, 0.15), (72, 1.9), (144, 3.8)),
        (
            Attack(0.16, 1.5, 72, Chair(0), 85, 0.9, 0.74),
            Attack(0.19, 1.9, 72, Chair(1), 68, 0.7, 0.5),
        ),
        (Written(0, 0, 96), Written(1, 0, 72)),
    )


def test_seal_covers_every_issued_view_and_audits_musical_time(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "audio"
    source.write_bytes(b"fixture")
    root = tmp_path / "session"
    folders = root / "predictions"
    run = begin_run(
        tmp_path,
        root,
        inputs=[source],
        output_dirs=[folders],
        settings={"audio": ["key"], "methods": list(ARMS)},
    )
    for name in ARMS:
        dest = folders / "key" / name
        details = edition(score(), dest)
        assert details["written"] == details["proposed"] == 2
        with (dest / "notes.csv").open() as f:
            a, b = list(csv.DictReader(f))
            assert a["staff"] == "Flute" and b["staff"] == "Oboe"
            assert a["heard_end_s"] != a["written_end_s"]
            assert float(a["written_onset_s"]) == pytest.approx(0.15)
        (dest / "attempt.json").write_text(json.dumps({**details, "audio": "key", "method": name}))
    sealed = run.seal()
    assert verify(root, sealed) == ["key"]
    (folders / "key" / "joint" / "concert.musicxml").write_text("different")
    with pytest.raises(ValueError):
        verify(root, sealed)
