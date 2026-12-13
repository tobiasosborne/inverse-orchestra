"""Small post-seal checks for natural voice diagnostics."""

from types import SimpleNamespace

import mido
import numpy as np
import pytest

from experiments.singing import FRAMES
from experiments.singing.read import METHODS
from scripts.singing_grade import cohort
from scripts.singing_infer import analyze
from scripts.singing_proxy import SATB, compare, sample, vocal_roll


def test_window_identity_and_threshold_calibration():
    assert cohort({"voice": {"corpus": "cantoria", "name": "a"}, "gain": -6}) == (
        "cantoria_quiet",
        "a",
    )
    assert cohort({"voice": {"corpus": "vocadito", "singer": "b"}, "gain": None}) == (
        "vocadito_solo",
        "b",
    )
    assert cohort({"voice": None, "bed": "music"}) == ("instrumental", "music")
    x = np.zeros((2, FRAMES))
    x[1] = 62
    x[0, 20:50] = 0.9
    reader = SimpleNamespace(track=lambda audio: {m: x for m in METHODS})
    _, report = analyze([], reader, {k: {"cut": 0.7} for k in METHODS})
    assert report["summary"]["ensemble"]["voiced_seconds"] == 1.2
    assert report["segments"][0]["median_pitch"] == 62


def test_drum_and_contrabass_are_not_singing_and_tempo_survives(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=200)
    tr = mid.add_track("CONTRABASS")
    tr.append(mido.Message("note_on", time=0, note=42))
    tr.append(mido.MetaMessage("set_tempo", time=200, tempo=1_000_000))
    tr.append(mido.Message("note_off", time=200, note=42))
    for name in sorted(SATB):
        tr = mid.add_track(name)
        if name == "ALTO":
            tr.append(mido.Message("note_on", time=200, note=61))
            tr.append(mido.Message("note_off", time=200, note=61))
    f = tmp_path / "concert.mid"
    mid.save(f)
    gold = vocal_roll(f)
    assert not gold[:, 42].any()
    assert np.flatnonzero(gold[:, 61]).tolist() == list(range(2, 8))
    mid.add_track("ALTO")
    mid.save(f)
    with pytest.raises(ValueError, match="Ambiguous"):
        vocal_roll(f)


def test_one_correct_voice_cannot_cover_polyphony():
    curve = np.zeros(20)
    curve[2], curve[7], curve[17] = 59.9, 60.2, 74.2
    proposed = sample(curve, 4)
    target = np.zeros((4, 128), bool)
    target[:2, [60, 67]] = True
    stats = compare(proposed, target)
    assert stats["matches"] == 2 and stats["estimated"] == 3 and stats["expected"] == 4
    assert stats["pitch_set_f1"] == pytest.approx(4 / 7)
    assert stats["any_pitch_given_both"] == 1 and stats["nonvocal_false_alarm"] == 0.5
    with pytest.raises(ValueError, match="recording"):
        sample(curve, 44)
    with pytest.raises(ValueError):
        sample(np.array([np.nan]), 1)
