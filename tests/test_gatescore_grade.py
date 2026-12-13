"""Duration diagnostics keep grid failures and ambiguous unisons visible."""

from fractions import Fraction as F

import pytest

from scripts.gatescore_grade import compare, pool
from scripts.gatescore_phrases import Event, assess
from scripts.live_grader import grid_coordinate
from symphony.score import Attack, Bar, Chair, Score, Written


def test_identical_onset_different_midi_release_and_named_value():
    key = (64, F(2))
    estimate = [(key, F(1, 2))]
    gate = compare(estimate, [(key, F(479, 960))])
    named = compare(estimate, [(key, F(1, 2))])
    assert gate["onsets"] == named["onsets"] == 1
    assert gate["correct"] == gate["available"] == gate["legal"] == 0
    assert named["correct"] == named["legal"] == 1
    # Decimal serialization is a third, explicitly different comparison.
    assert grid_coordinate(F(479, 960)) == F(1, 2)


def test_all_reference_rows_and_ties_at_a_unison_count():
    key = (60, F(0))
    ref = [(key, F(1)), (key, F(1, 2)), ((61, F(1)), None)]
    result = compare([(key, F(1)), (key, F(1)), ((61, F(1)), F(1))], ref)
    scores = pool([{"scores": {"full": {"named": result}}}], "full", "named")
    assert result["correct"] == 1 and result["reference"] == result["onsets"] == 3
    assert scores["f1"] == scores["conditional"] == pytest.approx(1 / 3)
    assert scores["representable_conditional"] == 0.5


def test_phrase_categories_exclude_ambiguous_pitch_copies():
    chair = Chair(0)
    attacks = (Attack(0, 0.35, 65, chair, 75, 0.9, 0.9), Attack(0.5, 0.8, 65, chair, 75, 0.9, 0.9))
    source = Score(
        (Bar(0, 96, 4, 4),), ((0, 0.0), (96, 2.0)), attacks, (Written(0, 0, 24), Written(1, 24, 36))
    )
    events = [
        Event(chair, 65, F(0), F(3, 4)),
        Event(chair, 65, F(1), F(1, 2)),
        Event(Chair(1), 65, F(1), F(1, 2)),
    ]
    scores = {"original": source, "full": source}
    voice = assess(source, scores, events, True)
    pitch = assess(source, scores, events, False)
    assert voice["unique"]["total"] == 2
    assert pitch["unique"]["total"] == 1
    assert pitch["repeat"]["total"] == pitch["gap"]["total"] == pitch["dotted_value"]["total"] == 1
