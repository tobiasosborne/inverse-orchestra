"""Synthetic checks of weighting, unison masking and label shifts."""

import numpy as np
import pytest

from experiments.lied.measure import Reference
from scripts.lied_crossvoice import donor_rows
from scripts.lied_data import DEV, TEST, TRAIN
from scripts.lied_sensitivity import (
    event_counts,
    frame_counts,
    frame_truth,
    paired,
    panel_summary,
    piano_sham,
)


def reference(voice, piano):
    return Reference(
        *(
            np.array(sorted(rows, key=lambda x: (x[0], -x[2])), float).reshape(-1, 3)
            for rows in (voice, piano)
        )
    )


def controls():
    return reference(
        [(0, 0.08, 60), (0.08, 0.12, 62), (0.12, 0.16, 64)],
        [(0, 0.04, 60), (0, 0.08, 72), (0.08, 0.12, 55), (0.12, 0.16, 72), (0.16, 0.20, 66)],
    )


def test_exact_unison_precedes_octave_or_fifth_and_keeps_all_nonsinging_detections():
    truth = frame_truth(controls(), 6)
    assert np.flatnonzero(truth.classes["unison"]).tolist() == [0]
    assert np.flatnonzero(truth.classes["octave_or_fifth"]).tolist() == [1, 2]
    assert np.flatnonzero(truth.classes["other"]).tolist() == [3]
    result = frame_counts(truth, [60, 60, 62, 65, 66, 69])
    assert [
        result[k] for k in ("non_unison_voiced", "non_unison_detected", "non_unison_correct")
    ] == [3, 5, 2]
    assert result["piano_false"] == result["quiet_false"] == 1
    one = panel_summary([{"song": 1, "counts": result}])
    assert one["macro"]["non_unison_pitch_f1"] == 0.5
    assert one["macro"]["other_recall"] == 0


def test_sham_uses_only_top_piano_key_and_external_activity_gate():
    truth = frame_truth(controls(), 6)
    raw = piano_sham(truth)
    assert raw.tolist() == [72, 72, 55, 72, 66, 0]
    gate = [True, False, True, False, True, True]
    assert piano_sham(truth, gate).tolist() == [72, 0, 55, 0, 66, 0]
    different_voice = reference([(0, 0.16, 72)], controls().piano)
    assert np.array_equal(raw, piano_sham(frame_truth(different_voice, 6)))
    with pytest.raises(ValueError, match="frame support"):
        piano_sham(truth, [True])


def test_label_modes_have_fixed_grid_and_preserve_half_open_boundaries():
    truth = controls()
    same = frame_truth(truth, 6)
    assert np.array_equal(same.voice, truth.frames(6)[0])
    coherent = frame_truth(truth, 6, 40, 40)
    voice_only = frame_truth(truth, 6, 40, 0)
    assert coherent.voice.tolist() == voice_only.voice.tolist() == [0, 60, 60, 62, 64, 0]
    assert np.flatnonzero(coherent.classes["unison"]).tolist() == [1]
    assert np.flatnonzero(voice_only.classes["unison"]).tolist() == []
    assert frame_truth(truth, 6, -40, -40).voice.tolist() == [60, 62, 64, 0, 0, 0]
    with pytest.raises(ValueError, match="frame grid"):
        frame_truth(truth, 6, 39, 0)


def test_voice_selection_respects_later_onset_and_lower_tie_pitch():
    ref = reference([(0, 0.12, 67), (0, 0.10, 65), (0.08, 0.12, 69)], [])
    assert frame_truth(ref, 4).voice.tolist() == [65, 65, 69, 0]


def test_note_shift_does_not_change_prediction_or_reference_support():
    voice = np.array([[0.2, 0.4, 60]])
    estimated = np.array([[0.2, 0.4, 60, 0.8]])
    base, shifted = event_counts(voice, estimated), event_counts(voice, estimated, 120)
    assert base["strict"] == 1
    assert shifted["strict"] == 0
    assert shifted["attacks"] == shifted["holds"] == 1
    assert base["reference_notes"] == shifted["reference_notes"] == 1
    assert list(voice[0]) == [0.2, 0.4, 60]


def test_paired_bootstrap_pools_takes_then_weights_songs_equally():
    short = frame_truth(reference([(0, 0.04, 60)], []), 1)
    long = frame_truth(reference([(0, 0.4, 60)], []), 10)
    optimistic = [
        {"song": 1, "counts": frame_counts(short, [60])},
        {"song": 1, "counts": frame_counts(short, [60])},
        {"song": 2, "counts": frame_counts(long, [0] * 10)},
    ]
    control = [
        {"song": 1, "counts": frame_counts(short, [0])},
        {"song": 1, "counts": frame_counts(short, [0])},
        {"song": 2, "counts": frame_counts(long, [0] * 10)},
    ]
    treatment = panel_summary(optimistic)
    result = paired(treatment, panel_summary(control))["pitch_f1"]
    assert treatment["macro"]["pitch_f1"] == 0.5
    assert treatment["pooled"]["rates"]["pitch_f1"] == 4 / 14
    assert result == {"mean": 0.5, "ci95": [0.0, 1.0], "songs": 2, "deltas": {"1": 1.0, "2": 0.0}}
    assert paired(treatment, panel_summary(control))["unison_recall"]["songs"] == 0


def test_fixed_epoch_fitting_excludes_all_validation_and_opposite_rows():
    catalogue = [
        {"song": song, "performance": p}
        for song in sorted((*TRAIN, *DEV, *TEST))
        for p in ("HU33", "SC06")
    ]
    for who in ("hu33", "sc06"):
        rows = donor_rows(catalogue, who)
        assert {r["song"] for r in rows} == set(TRAIN)
        assert {r["performance"] for r in rows} == {who.upper()}
    extra = donor_rows(catalogue, "hu33")[0]
    with pytest.raises(ValueError, match="exactly the thirteen donor songs"):
        donor_rows([*catalogue, extra], "hu33")
