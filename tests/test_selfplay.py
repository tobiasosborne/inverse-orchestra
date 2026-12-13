"""Signal-only, matching, decision, release and teaching checks without recordings."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from experiments.sections.detect import Evidence
from experiments.selfplay.acoustic import describe
from experiments.selfplay.doubles import STUDIES, double
from experiments.selfplay.front import fixed
from experiments.selfplay.head import relabel, retune
from experiments.selfplay.measure import labels, pairs, score
from experiments.selfplay.motion import modulation
from experiments.selfplay.music import DEV, TRAIN, jobs, variant
from experiments.selfplay.studio import RATE
from orchestra.parts import PARTS
from scripts.selfplay_forecast import METHODS, worker_files
from scripts.selfplay_grade import summarize


def test_training_reserves_compositions():
    assert not set(TRAIN) & set(DEV)
    assert {k for k, _ in STUDIES} == set(TRAIN)
    assert {k for k, _ in jobs()} == set(TRAIN + DEV)
    assert all(len(variant(*job)[0].attacks) > 0 for job in jobs())
    for name, i in STUDIES:
        normal = variant(name, i)[0]
        dense = double(name, i)[0]
        assert dense.attacks[: len(normal.attacks)] == normal.attacks
        assert len(dense.attacks) > len(normal.attacks)
    with pytest.raises(ValueError):
        double(DEV[0], 0)


def test_one_predicted_attack_can_only_cover_one_reference():
    ref = np.array([[0.4, 0.8, 60, 8], [0.4, 1.0, 60, 9], [0.55, 0.9, 60, 8]])
    guess = np.array([[0.475, 0.7, 60, 8, 2, 0.81]])
    metrics = score(ref, guess)
    assert metrics["pitch"]["matches"] == metrics["section"]["matches"] == 1
    assert metrics["strict"]["matches"] == 0
    assert metrics["hold"]["matches"] == 0
    guess[0, 1] = 0.75
    assert score(ref, guess)["hold"]["matches"] == 1
    e = SimpleNamespace(meta=guess[:, :3], support=np.array([0.8]))
    answer = labels(ref, e)
    assert answer.sum() == 2 and answer[0, 8] == answer[0, 9] == 1
    # Distinct attacks on different sections cannot teach an artificial doubling.
    later = ref[[0, 2]].copy()
    later[1, 3] = 9
    assert labels(later, e).sum() == 1
    assert len(pairs(ref, np.empty((0, 6)))) == 0


def test_calibrated_relabel_preserves_doubled_inventory():
    meta = np.array([[0.1, 0.4, 62], [0.45, 0.95, 68]])
    priors = np.zeros((2, len(PARTS)))
    confidence = np.zeros((2, 12))
    confidence[0, [0, 8]] = 0.9
    confidence[1, 1] = 0.9
    e = Evidence(meta, np.ones(2), priors, confidence, confidence, confidence, confidence)
    drums = np.empty((0, 6))
    original = fixed(e, np.ones(60), drums)
    assert len(original) == 3
    ctrl = retune(e, 0.25, drums)
    assert sorted(original.tolist()) == sorted(ctrl.tolist())
    estimate = np.zeros_like(priors)
    estimate[0, 12] = 1.0
    estimate[0, 2] = 0.75
    estimate[1, 9] = 0.9
    changed = relabel(e, original, estimate)
    assert np.array_equal(changed[:, :3], original[:, :3])
    assert sorted(changed[:, 3]) == [2, 9, 12]


def test_room_assignment_only_enters_the_grade():
    def row(value):
        return {k: {"f1": value} for k in ("section", "pitch", "hold", "strict")}

    near = {name: row(0.1) for name in METHODS}
    far = {name: row(0.1) for name in METHODS}
    near["one"] = row(0.95)
    far["two"] = row(0.75)
    result = summarize({"near": near, "far": far})
    assert result["matched"]["section"] == pytest.approx(0.85)
    assert result["mismatched"]["section"] == pytest.approx(0.1)


def test_direction_comes_from_waveform_not_identifier(tmp_path):
    clock = np.arange(RATE) / RATE
    pressure = np.sin(clock * 2 * np.pi * 440) * 0.3
    meta = np.array([[0.1, 0.83, 69]])
    left = tmp_path / "a.wav"
    right = tmp_path / "b.wav"
    sf.write(left, np.stack((pressure, 0.35 * pressure), 1), RATE)
    sf.write(right, np.stack((0.35 * pressure, pressure), 1), RATE)
    m1, s1 = describe(left, meta)
    m2, s2 = describe(right, meta)
    assert np.isfinite(m1).all() and np.isfinite(s1).all()
    np.testing.assert_allclose(m1, m2, atol=1.0e-6)
    assert s1[0, 14] < -0.6 and s2[0, 14] > 0.6
    assert np.isfinite(modulation(left, meta)).all()


def test_only_runtime_files_reach_the_worker():
    paths = set(worker_files())
    assert Path("scripts/selfplay_worker.py") in paths
    assert not {p for p in paths if p.suffix in (".wav", ".musicxml", ".mid", ".csv")}
    for bad in (
        "selfplay_music",
        "visiting_piece",
        "selfplay_grade",
        "selfplay_audio",
        "examples.json",
        "learn/",
        "selfplay/studio.py",
        "/selfplay/train.py",
    ):
        assert not any(bad in str(path) for path in paths)
