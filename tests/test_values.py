"""Small independent scores for written rhythm revision, no local data required."""

import numpy as np
import pytest

from experiments.values import revise
from experiments.values.pulse import subdivision
from scripts.values_fit import fit
from scripts.values_labels import pairs
from scripts.values_predict import candidates
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.transcribe import edition


def score(rows, *, bars=None, spq=0.5):
    """Acoustic onset in ticks, length in seconds, pitch, desk, start and stop."""
    bars = bars or (Bar(0, 96, 4, 4),)
    end = bars[-1].stop
    return Score(
        bars,
        ((0, 0.0), (end, end * spq / 24)),
        tuple(
            Attack(t * spq / 24, t * spq / 24 + duration, p, chair, 75, 1, 1)
            for t, duration, p, chair, _, _ in rows
        ),
        tuple(Written(j, start, stop) for j, (*_, start, stop) in enumerate(rows)),
    )


def test_dry_sustained_and_control():
    def phrase(length):
        return score([(t, length, 65, Chair(0), t, t + 6) for t in (0, 24, 48, 72)])

    dry = phrase(0.10)
    wet = phrase(0.49)
    assert revise(dry).ledger() == revise(wet).ledger()
    assert all(n.stop - n.start == 24 and n.detached for n in revise(dry).notes)
    assert all(not n.detached for n in revise(wet).notes)
    assert [n.stop - n.start for n in candidates(dry, "release", {}).notes] == [4] * 4
    assert [n.stop - n.start for n in candidates(dry, "next", {}).notes] == [24, 24, 24, 4]
    assert revise(dry).attacks is dry.attacks


def test_triplet_recovery_and_fixed_onsets():
    straight = (0, 6, 18, 24, 30, 42, 48, 54, 66, 72, 78, 90)
    source = score([(8 * j, 0.15, 65 + j, Chair(11), a, a + 6) for j, a in enumerate(straight)])
    result = revise(source)
    assert [n.start for n in result.notes] == list(range(0, 96, 8))
    assert [n.start for n in revise(source, move=False).notes] == list(straight)
    assert result.clock is source.clock and result.bars is source.bars
    assert result.alignment()["maximum_seconds"] < 1e-10
    assert subdivision(source)[1].tolist() == [8] * len(straight)


def test_triplet_cannot_erase_same_pitch_repetitions():
    entries = [(8 * j, 0.15, 65 + j, Chair(0), 8 * j, 8 * j + 8) for j in range(12)]
    entries.extend([(7, 0.03, 60, Chair(9), 6, 9), (9, 0.1, 60, Chair(9), 9, 15)])
    source = score(entries)
    result = revise(source)
    assert sorted(n.attack for n in result.notes) == list(range(14))
    assert [n.start for n, a in result.rows() if a.pitch == 60] == [6, 9]


def test_chord_across_barlines_different_releases_roundtrips(tmp_path):
    source = score(
        [
            (0, 2.25, 74, Chair(8), 0, 24),
            (0, 0.25, 69, Chair(8), 0, 24),
            (0, 2.0, 74, Chair(8, 2), 0, 72),
            (96, 0.25, 74, Chair(8), 96, 108),
        ],
        bars=(Bar(0, 72, 3, 4), Bar(72, 144, 6, 8)),
    )
    result = candidates(source, "release", {})
    by_id = {n.attack: n for n in result.notes}
    assert by_id[0].stop == 96
    assert by_id[1].stop == 12 and by_id[1].voice != by_id[0].voice
    assert by_id[2].stop == 96 and by_id[2].voice == 1
    assert edition(result, tmp_path / "out")["written"] == 4


def test_empty_and_invalid_coefficients():
    empty = score([])
    assert revise(empty) is empty
    one = score([(0, 0.5, 65, Chair(9), 0, 24)])
    for weights in ({"missing": 1.0}, {"release": float("nan")}):
        with pytest.raises(ValueError):
            revise(one, weights)


def test_pooled_softmax_matches_each_target_against_own_candidates():
    rows = [
        (
            ("a", "b"),
            np.array([[1.0, 0.0], [0, 1], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
            np.array([True, False, False, False, True]),
            np.array([True, False, True, False, False]),
            2,
        )
    ]
    model = fit(rows)
    assert model["a"] > 0 > model["b"]
    assert set(fit(rows, omit={"b"})) == {"a"}
    rows[0][2][0] = False
    with pytest.raises(ValueError, match="one target"):
        fit(rows)


def test_acoustic_matching_ignores_written_lengths_and_respects_multiplicity():
    source = score([(1, 0.5, 60, Chair(8), 0, 24), (2, 0.2, 60, Chair(9), 0, 12)])
    ref = np.array([[0.04, 0.5, 60, 8], [0.02, 0.2, 60, 8]])
    assert len(pairs(source, ref)[0]) == 1
    i, j = pairs(source, ref, section=False)
    assert list(zip(i, j, strict=True)) == [(0, 1), (1, 0)]


def test_scaled_diagnostic_is_separate_from_strict_xml(tmp_path):
    from dataclasses import replace

    from scripts.beethoven_grade import read_musicxml
    from scripts.values_grade import diagnose, metrics

    source = score([(0, 0.12, 72, Chair(8), 0, 12), (24, 0.1, 60, Chair(9), 24, 30)])
    # Keep the association by attack ID, even if the score rows are reordered.
    diagnostic = diagnose(
        replace(source, notes=source.notes[::-1]), {"section": ([0, 1], np.array([24, 12]))}, 0.5
    )
    assert diagnostic["section_scaled"]["correct"] == 2
    assert diagnostic["section_native"]["correct"] == 0
    edition(source, tmp_path / "original")
    target = replace(source, notes=(Written(0, 0, 24), Written(1, 24, 36)))
    edition(target, tmp_path / "target")
    outputs = [
        read_musicxml(
            tmp_path / name / "concert.musicxml",
            {c.code: (c.section, c.desk) for c in source.chairs},
        )
        for name in ("original", "target")
    ]
    result = metrics(*outputs)
    assert result["desk_onset"]["correct"] == 2
    assert result["desk"]["correct"] == 0


def test_transfer_keeps_chair_and_timing_but_discards_linked_durations(tmp_path):
    import json

    from scripts.values_predict import quartet_score

    record = {
        "bars": [0, 48],
        "meters": [[4, 4]],
        "times": [0.0, 0.5, 1.0, 1.5, 2.0],
        "key": 0,
        "mode": "major",
        "notes": [["Violin II", 0, 6, 66, 0.0, 0.47], ["Violin I", 0, 12, 66, 0.01, 0.42]],
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps(record))
    result = quartet_score(path)
    record["notes"][0][2] = 48
    path.write_text(json.dumps(record))
    assert result == quartet_score(path)
    assert [a.chair.desk for a in result.attacks] == [2, 1]
    assert result.clock[-1] == (96, 2.0)
