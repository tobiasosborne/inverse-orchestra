"""Synthetic re-clocking verifies the exported edition without reference data."""

from dataclasses import replace

import numpy as np

from experiments.conductor import Clock
from orchestra.parts import REF_NAMES
from symphony.quantize import arrange
from symphony.score import Attack, Chair, Score
from symphony.transcribe import edition


def test_reclock_keeps_sound_and_roundtrips_written_exports(tmp_path):
    clock = Clock(
        times=np.array([0.0, 1.0, 2.0]),
        quarters=np.array([0.0, 1.0, 2.0]),
        bars=np.array([0.0, 2.0]),
        meters=((2, 4),),
    )
    attacks = (
        Attack(0.1, 0.6, 60, Chair(REF_NAMES["Violin"]), 80, 0.9, 0.9),
        Attack(0.1, 0.6, 64, Chair(REF_NAMES["Violin"]), 80, 0.9, 0.9),
        Attack(0.9, 1.6, 60, Chair(REF_NAMES["Cello"]), 80, 0.9, 0.9),
    )
    score = arrange(attacks, clock)
    assert len(score.attacks) == len(attacks)
    for before, after in zip(attacks, score.attacks, strict=True):
        assert before == replace(after, chair=before.chair)
    result = edition(score, tmp_path / "edition")
    assert result["proposed"] == len(attacks)
    assert {"ledger.json", "concert.musicxml", "score.mid", "notes.csv"} == set(result["digests"])
    assert Score.load(tmp_path / "edition/ledger.json") == score
