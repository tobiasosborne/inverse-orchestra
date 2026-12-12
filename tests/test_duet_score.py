from collections import Counter
from dataclasses import replace

import numpy as np

from experiments.duet.pulse import infer
from experiments.duet.score import arrange
from experiments.duet.write import count_events, ledger, playback, write
from scripts.duet_written import click_f1, written


def simple():
    beats = np.full((2, 1050), -8.0)
    beats[0, np.arange(35) * 30 + 8] = 6.0
    beats[1, np.arange(11) * 90 + 38] = 6.0
    notes = []
    for i in range(35):
        t = 0.16 + i * 0.6
        notes.extend(
            [(t, t + 0.54, 69 + i % 3, 1), (t + 0.008, t + 0.36, 64, 0), (t, t + 0.4, 48, 0)]
        )
    return {"beat": beats, "base": np.empty((0, 4))}, np.asarray(notes)


def test_duet_meter_and_chord_export(tmp_path):
    d, notes = simple()
    choice = infer(d["beat"], notes)
    assert choice.meter == (3, 4) and choice.phase == 1
    draft = arrange(d, notes)
    assert draft.pickup == 12
    assert len(ledger(draft)) == len(notes)
    path = tmp_path / "score.musicxml"
    write(draft, path)
    assert count_events(path) == Counter(ledger(draft))
    playback(draft, tmp_path / "example.mid")
    result = written(path, path)
    assert result["grid"] and result["hands"]["f1"] == 1
    assert result["written"]["correct"] == len(notes)


def test_tied_chord_across_a_bar(tmp_path):
    d, notes = simple()
    notes = notes[(notes[:, 0] < 0.3) | (notes[:, 0] > 1.8)]
    notes[:3, 1] = 1.67
    draft = arrange(d, notes)
    ch = draft.parts[0][0]
    ch.b = draft.bars[1] + 6
    ch.notes = (*ch.notes, replace(ch.notes[0], pitch=76))
    path = tmp_path / "tied.musicxml"
    write(draft, path)
    assert count_events(path) == Counter(ledger(draft))
    assert written(path, path)["clipped_ties"] == 0


def test_a_downbeat_cannot_match_twice():
    result = click_f1([0.99, 1.02], [1.0])
    assert result["correct"] == 1 and result["recall"] == 0.5


def test_portable_runner_identity():
    from pathlib import Path

    import pytest

    from scripts.duet_score import archived_runner, code

    sources = code()
    assert all(not Path(k).is_absolute() for k in sources)
    sources["/previous/checkout/scripts/duet_score.py"] = sources.pop("scripts/duet_score.py")
    assert not archived_runner({"source": sources})
    sources["experiments/duet/pulse.py"] = "changed"
    with pytest.raises(ValueError):
        archived_runner({"source": sources, "git": "0" * 40})


def test_external_draft_preserves_score_without_benchmark_credit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest

    from scripts import duet_draft
    from scripts.duet_publish import lily

    data, events = simple()
    draft = arrange(data, events)
    monkeypatch.setattr(
        duet_draft, "validator", lambda: SimpleNamespace(assertValid=lambda _: None)
    )
    external = duet_draft.export(draft, tmp_path / "outside")
    original = duet_draft.export(draft, tmp_path / "benchmark", kraisler=True)
    assert "KRAISLER" not in external.read_text() and "KRAISLER" in original.read_text()
    assert "KRAISLER" not in lily(draft, "Duet", external=True)
    assert written(original, external)["written"]["f1"] == 1
    with pytest.raises(FileExistsError):
        duet_draft.transcribe(tmp_path / "absent.wav", tmp_path / "outside")
