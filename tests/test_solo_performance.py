"""Asset-free checks of the wordless player and complete printed-staff diagnostic."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from experiments.soloist.colour import RATE, motion, observations
from experiments.soloist.play import stem_level, vocal_line
from scripts.solo_print_grade import compare, sequence
from symphony.score import Attack, Bar, Chair, Score, Written


def line():
    return Score(
        (Bar(0, 96, 4, 4),),
        ((0, 0.1), (96, 2.1)),
        (Attack(0.25, 1.14, 64, Chair(12), 72, 0.8, 0.9),),
        (Written(0, 0, 48),),
    )


def test_estimated_control_cannot_leak_into_written_timing():
    first = line()
    second = replace(
        first, attacks=(replace(first.attacks[0], start=0.1, end=1.5, confidence=0.15),)
    )
    a, _ = vocal_line(first, "readback", None)
    b, _ = vocal_line(second, "readback", {"vowels": "i"})
    assert (
        a == b and a.tones[0].start_s == 0.1 and a.tones[0].end_s == 1.1 and a.tones[0].vowel == "o"
    )
    session = {
        "role": "A",
        "tones": [{"start_s": 0.25, "end_s": 1.14, "pitch": 64, "vowel": "i"}],
        "player": {},
    }
    performed, _ = vocal_line(first, "performance", session)
    assert performed.tones[0].start_s == 0.25 and performed.tones[0].vowel == "i"
    with pytest.raises(ValueError):
        vocal_line(second, "performance", session)


def test_periodic_pitch_estimate_and_relative_level():
    t = np.arange(100) / 80
    rate, depth = motion(37 * np.sin(t * 2 * np.pi * 6), 200)
    assert abs(rate - 6.0) < 0.12 and abs(depth - 37) < 0.6
    assert motion(np.full_like(t, 10.0), 200) is None
    y = np.sin(2 * np.pi * 330 * np.arange(2 * RATE) / RATE)
    harmonics, level, cents, _ = observations(y, line().attacks[0])
    assert np.median(harmonics[:, 0]) > np.max(np.median(harmonics[:, 2:], axis=0)) * 10
    assert abs(np.median(cents)) < 10 and np.isfinite(level).all()
    assert stem_level(2 * y) == pytest.approx(2 * stem_level(y))


def test_order_alone_cannot_credit_duration_or_a_missing_meter():
    assert sequence([60, 60, 62], [60, 62])["matched"] == 2
    assert sequence([60, 62], [62, 60])["matched"] == 1
    assert sequence([61, 62], [60, 62])["levenshtein"] == 1
    source = {
        "complete": True,
        "unresolved": [],
        "bars": [{"meter": [4, 4], "length": "4"}],
        "notes": [
            {
                "pitch": 60,
                "bar": 1,
                "duration": "1",
                "offset": "0",
                "step": "C",
                "alter": 0,
                "octave": 4,
            }
        ],
    }
    result = {
        "grid": [((2, 2), Fraction(4))],
        "grace_notes_excluded": 0,
        "unpitched_notes_excluded": 0,
        "notes": [
            {
                "pitch": 60,
                "bar": 1,
                "duration": Fraction(1),
                "offset": Fraction(0),
                "spelling": ("C", 0, 4),
            }
        ],
    }
    raw = {"pitches": [60], "written": 1}
    grades = compare(source, result, raw)
    assert grades["elapsed_span"]["matched"] == 1 and not grades["exact"]["matched"]
    result["grid"] = [((4, 4), Fraction(4))]
    assert compare(source, result, raw)["exact"]["matched"] == 1
    result["notes"][0]["spelling"] = ("B", 1, 3)
    assert not compare(source, result, raw)["exact"]["matched"]
