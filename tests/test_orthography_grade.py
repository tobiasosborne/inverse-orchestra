"""The key and spelling diagnostics use fixed attacks and distinct denominators."""

from dataclasses import replace

import numpy as np

from experiments.orthography import Model, propose, rekey
from experiments.orthography.evidence import Evidence
from experiments.orthography.spelling import STEP
from scripts.orthography_errors import collisions
from scripts.orthography_grade import changes, grade
from scripts.orthography_predict import ARMS, SPELL, neutral, readings, shuffled


def test_change_boundaries_consume_each_change_once():
    truth = np.array([0, 2, 2, 2, 2, 0, 2])
    estimate = np.array([0, 0, 0, 2, 2, 2, 2])
    assert changes(truth, estimate, 0) == 0
    assert changes(truth, estimate, 3) == 1
    assert changes(truth, truth, 0) == 3
    assert changes(truth, -truth, 0) == 1


def test_neutral_table_does_not_drop_coincident_unisons_or_read_source_keys():
    data = Evidence(
        np.array([[4, 4, 96], [4, 4, 96]]),
        np.array(
            [
                [0, 36, 60, 0, 0.7, 1],
                [0, 48, 60, 0, 0.9, 0.6],
                [24, 54, 60, 0, 0.5, 0.9],
                [48, 72, 64, 1, 0.5, 1.0],
                [72, 96, 67, 0, 0.5, 0.8],
            ]
        ),
    )
    score = neutral(data)
    assert len(score.notes) == 5
    assert len({a.chair for a in score.attacks[:3]}) == 3
    model = Model(np.zeros((9, 12)), np.zeros(99))
    revised = rekey(score, model)
    assert replace(revised, bars=score.bars) == score
    assert len(propose(revised, model)) == 5
    keys, modes, letters = readings(score, model)
    assert keys.shape == modes.shape == (len(ARMS), 2) and letters.shape == (len(SPELL), 5)


def test_matching_requires_intact_source_identity_and_excludes_insertions():
    meter = np.array([[4, 4, 96]])
    notes = np.array([[0, 24, 60, 0], [24, 48, 62, 0], [48, 72, 64, 0]])
    ref = {"fifths": np.array([0]), "mode": np.array([-1]), "step": np.array([0, 1, 2])}
    heard = notes.copy()
    heard[1, 1] += 3
    trial = {
        "x_notes": heard,
        "x_trace": np.array([0, 1, -1]),
        "x_keys": np.zeros((len(ARMS), 1), int),
        "x_mode": np.zeros((len(ARMS), 1), int),
        "x_steps": np.tile([0, 1, 2], (len(SPELL), 1)),
    }
    report = grade(meter, notes, ref, trial, "x")
    assert report["intact"] == 1 and report["observations"] == 3
    assert report["local"]["signature"] == 1 and report["known_mode"] == 0
    assert report["proposed"]["letters"] == 1


def test_context_shuffle_preserves_pitch_class_and_signature():
    pc = np.tile(np.arange(12), 5)
    keys = np.repeat([-3, 2, -3, 2, -3], 12)
    mode = np.zeros(len(pc), int)
    steps = STEP[pc, np.arange(len(pc)) // 12 % 2]
    control = shuffled(steps, pc, keys, mode)
    for k in np.unique(keys):
        for pitch in np.unique(pc):
            ix = (keys == k) & (pc == pitch)
            assert sorted(steps[ix]) == sorted(control[ix])
    rows = np.array([[0, 4, 66, 2], [0, 4, 66, 3], [0, 2, 66, 1], [12, 24, 66, 0]])
    assert collisions(rows, np.array([3, 4, 3, 3])) == (1, 1)
