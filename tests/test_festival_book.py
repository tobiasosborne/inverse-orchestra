"""Instrumental identity and unplaced SATB rows remain explicit during publication."""

import numpy as np
import pytest

from symphony.chorus import CHOIR, replace_chorus
from symphony.engraving import audit_publication, publish
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.transcribe import edition


def score():
    return Score(
        (Bar(0, 96, 4, 4),),
        ((0, 0.0), (96, 2.0)),
        (
            Attack(0.0, 1.0, 48, Chair(10), 70, 0.8, 0.9),
            Attack(0.0, 0.5, 72, Chair(12), 74, 0.3, 0.2),
        ),
        (Written(0, 0, 48), Written(1, 0, 24)),
    )


def parts():
    return np.array(
        [
            [0, 0.5, 70, 0, 0.8, 67, 77],
            [0, 0.5, 70, 1, 0.6, 50, 45],
            [0.6, 1.1, 58, 2, 0.61, 55, 61],
            [0.7, 1.3, 42, 3, 0.52, 42, 54],
            [3.1, 3.8, 58, 3, 0.83, 90, 78],
        ]
    )


def test_group_unisons_and_rejected_attacks_survive_book_assembly(tmp_path):
    base = score()
    chorus, full, cross = replace_chorus(base, parts())
    assert full.clock == base.clock and full.bars == base.bars
    assert cross["original_orchestral_indices"] == [0]
    assert cross["replaced"] == [1]
    assert cross["unplaced_rows"] == [4]
    assert cross["end_velocity_by_row"] == [77, 45, 61, 54, 78]
    assert len(chorus.attacks) == 5 and len(chorus.notes) == 4
    assert all(c in full.chairs for c in CHOIR)
    assert (base.notes[0], base.attacks[0]) in list(full.rows())
    assert [a.pitch for _, a in chorus.rows()][:2] == [70, 70]
    assert edition(full, tmp_path / "combined")["written"] == 5
    publish(chorus, tmp_path / "choir", pdf=False, part_musicxml=True)
    audit_publication(chorus, tmp_path / "choir")


@pytest.mark.parametrize(
    "column,value", [(0, -1), (2, 67.1), (3, 0.5), (3, 4), (4, np.nan), (6, 151)]
)
def test_bad_row_cannot_rebind_a_vocal_part(column, value):
    x = parts()
    x[0, column] = value
    with pytest.raises(ValueError):
        replace_chorus(score(), x)


def test_reject_same_line_overlap_or_no_placeable_part():
    x = parts()
    x[1, 3] = 0
    with pytest.raises(ValueError, match="Overlapping"):
        replace_chorus(score(), x)
    with pytest.raises(ValueError, match="inside"):
        replace_chorus(score(), x[4:])


def test_readback_uses_written_desks_and_normalizes_the_sum_once():
    from scripts.study_performance import SR, balance, chorus_lines

    _, full, _ = replace_chorus(score(), parts())
    lines = chorus_lines(full)
    assert [r.role for r in lines] == list("SATB")
    assert [len(r.tones) for r in lines] == [1, 1, 1, 1]
    assert lines[2].tones[0].start_s == float(
        full.time(next(n.start for n, a in full.rows() if a.chair == CHOIR[2]))
    )
    x = np.zeros((SR, 2), np.float32)
    x[: SR // 2] = 0.04
    y = x.copy()
    y[SR // 3 :] = 0.2
    stems, _ = balance(x, y)
    assert abs(stems["ensemble"]).max() <= 0.891
    np.testing.assert_allclose(stems["ensemble"], stems["orchestra"] + stems["choir"], atol=1.0e-6)
    with pytest.raises(ValueError):
        balance(x, y[1:])
