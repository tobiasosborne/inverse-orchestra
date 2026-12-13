import json
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import cycle_run
from scripts.cycle_grade import METRICS, measure, recovered
from scripts.cycle_listen import ARMS, acoustic
from symphony.score import Attack, Bar, Chair, Score, Written


def case(signature=(6, 8), offset=0):
    return Score(
        (Bar(0, 72, *signature),),
        ((0, 0.0), (72, 3.0)),
        (Attack(0.1, 0.8, 67, Chair(1), 72, 0.8, 0.9),),
        (Written(0, offset, offset + 24),),
    )


def test_change_of_meter_loses_exact_onsets_but_keeps_performance():
    ref = [(1, 67, 0.1, 0.7, Fraction(0), Fraction(1))]
    hit = measure(ref, case())
    assert all(hit[k]["f1"] == 1 for k in METRICS)
    changed = measure(ref, case((3, 4)))
    assert changed["exact"]["correct"] == 0 and changed["bar_onset"]["correct"] == 1
    shifted = measure(ref, case(offset=2))
    assert shifted["exact"]["correct"] == 0 and shifted["elapsed"]["correct"] == 1
    assert shifted["section100"]["correct"] == 1


def test_unison_and_offgrid_denominators_include_failed_predictions():
    ref = [
        (1, 67, 0.1, 0.7, Fraction(0), Fraction(1)),
        (1, 67, 0.1, 0.7, Fraction(1, 48), Fraction(1)),
    ]
    report = measure(ref, case())
    assert all(report[k]["correct"] == 1 and report[k]["reference"] == 2 for k in METRICS)
    failed = measure(ref, None)
    assert all(failed[k]["f1"] == 0 and failed[k]["reference"] == 2 for k in METRICS)


def test_close_partial_keeps_existing_attempts_and_missing_arms_count_as_failures(tmp_path):
    p = tmp_path / ARMS[0] / "attempt.json"
    p.parent.mkdir()
    p.write_text('{"ok":true}')
    cycle_run.close_failed(tmp_path, "stopped")
    assert json.loads(p.read_bytes()) == {"ok": True}
    other = tmp_path / ARMS[1]
    sealed = {str(other / "attempt.json"): "unused"}
    assert recovered(other, sealed) is None
    with pytest.raises(ValueError):
        recovered(other, {})


def test_worker_excludes_render_program_and_host_paths(monkeypatch):
    monkeypatch.setattr(cycle_run, "sources", lambda: ["experiments/sections/detect.py"])
    monkeypatch.setattr(cycle_run, "worker_files", lambda: ["scripts/selfplay_worker.py"])
    assert cycle_run.mounted() == ["experiments/sections/detect.py", "scripts/cycle_listen.py"]
    for forbidden in ("outputs/track.wav", "answer.mid", "symphony/midi_performance/example.py"):
        monkeypatch.setattr(cycle_run, "sources", lambda s=forbidden: [s])
        with pytest.raises(ValueError):
            cycle_run.mounted()


def test_student_assignments_must_still_point_to_the_acoustic_observation():
    evidence = SimpleNamespace(meta=np.array([[0.2, 1.3, 70]]), support=[0.5])
    row = np.array([[0.2, 1.3, 70, 2, 0, 0.7]])
    result = acoustic(row, evidence, np.ones(10), [])
    assert result[0].part == 2 and result[0].start == 0.2
    row[0, 0] = 0.22
    with pytest.raises(ValueError):
        acoustic(row, evidence, np.ones(10), [])
