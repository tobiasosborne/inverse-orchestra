"""One-to-one scoring and reference checks on tiny invented note ledgers."""

from pathlib import Path

import numpy as np
import pytest

from experiments.foundation.candidates import inventory
from scripts.foundation_audit import capacity, restore
from scripts.foundation_grade import audit, metrics, octaves
from scripts.foundation_predict import array
from symphony.score import Attack, Chair


def event(t, p, section):
    return Attack(t, t + 0.25, p, Chair(section), 80, 0.70, 0.65)


def test_same_pitch_wrong_role_counts_only_in_pitch_control():
    truth = np.array([[0, 0.25, 40, 11], [0.02, 0.27, 40, 11], [0.25, 0.5, 60, 8]])
    guess = array([event(0.04, 40, 10), event(0.26, 60, 8)])
    scores = metrics(truth, guess)
    assert scores["all_pitch100"].tolist() == [2, 2, 3]
    assert scores["all_section100"].tolist() == [1, 2, 3]
    assert scores["low_pitch50"].tolist() == [1, 1, 2]
    assert scores["bass_section50"].tolist() == [0, 0, 2]


def test_virtual_octave_is_a_ceiling_and_each_row_is_used_once():
    attacks = [event(0.20, 52, 10)]
    events = restore(array(attacks))
    assert tuple(attacks) == events
    candidates = inventory(events, ())
    truth = np.array([[0.15, 0.45, 40, 11], [0.23, 0.41, 40, 11]])
    result = capacity(truth, candidates, 11)
    assert result == {"joint": 0, "any_section": 0, "plus_views": 0, "plus_octaves": 1, "target": 2}


def test_gross_recoveries_are_distinct_from_net_and_new_attacks():
    old = array([event(0.1, 40, 11), event(0.5, 50, 10)])
    new = array([event(0.5, 50, 10), event(0.5, 38, 11), event(0.8, 35, 11)])
    truth = np.array([[0.1, 0.35, 40, 11], [0.5, 0.75, 50, 10], [0.5, 0.75, 38, 11]])
    log = {
        "removed": [0],
        "added": [
            {"section": 11, "pitch": 38, "start": 0.5, "origin": "octave"},
            {"section": 11, "pitch": 35, "start": 0.8, "origin": "alternate"},
        ],
    }
    report = audit(truth, old, new, log)["bass"]
    assert report["gained"] == report["lost"] == 1
    assert report["added_alternate"] == 1 and report.get("recovered_alternate", 0) == 0
    assert report["recovered_octave"] == 1 and report["octave_after"] == 1
    with pytest.raises(ValueError, match="Recorded edits"):
        audit(truth, old, new, log | {"removed": []})


def test_pitch_convention_audit_refuses_any_nontraining_passage():
    with pytest.raises(ValueError, match="training"):
        octaves(Path("BSED-11_1_example.wav"))


def test_development_masks_partition_basses_and_only_hide_selected_pitches():
    from scripts.foundation_occlusion import hide

    events = [
        event(0, 40, 11),
        event(0, 40, 10),
        event(0, 52, 10),
        event(0.3, 41, 11),
        event(0.6, 41, 11),
        event(1.0, 40, 11),
    ]
    masks = [hide(events, i, "label") for i in range(3)]
    assert sorted(j for indices, _ in masks for j in indices) == [0, 3, 4, 5]
    assert masks[0][1] == tuple(events[1:5])
    assert hide(events, 0, "pitch")[1] == tuple(events[2:5])
