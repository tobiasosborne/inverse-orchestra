from fractions import Fraction as F

import numpy as np
import pytest

from scripts.adaptation_grade import assess, groups, locate, paired, timed
from scripts.strings_grade import empty, kern, normalize_spines


def test_alignment_does_not_consult_reference(tmp_path):
    x = np.random.default_rng(42).normal(size=1024)
    start, corr = locate(x, x[73:773] / 2)
    assert start == 73 and corr == pytest.approx(1)
    f = tmp_path / "align.csv"
    f.write_text("start_time,end_time,note,instrument\n72,83,60,41\n73,94,62,41\n773,821,64,42\n")
    ref = timed(f, {"start": start, "frames": 700})
    assert ref.shape == (1, 4)
    assert tuple(ref[0]) == (0, 21 / 44100, 62, 41)


def staff(pitches, fifths=0):
    t = empty()
    t["notes"] = [(F(i), F(1), p, 0, 0, F(i)) for i, p in enumerate(pitches)]
    t["bars"] = [("4/4", fifths, F(len(pitches)))]
    return t


def test_range_is_player_specific_and_failure_counts():
    fit = {"Violin I": staff([60, 64]), "Viola": staff([62])}
    ref = {"Violin I": staff([60, 62, 66], 1), "Viola": staff([62])}
    bins = groups(ref, fit)
    assert [bins[k].total() for k in ("repeated", "inside", "outside", "new_signature")] == [
        2,
        1,
        1,
        3,
    ]
    assert bins["new_context"].total() == 2
    result = assess({}, ref, [], [], [], np.empty((0, 4)), bins)
    assert result["written_part"] == {"correct": 0, "expected": 4, "predicted": 0, "f1": 0}
    assert result["groups"]["inside"] == [0, 1]


def test_pairs_include_unchanged_works():
    s = paired([0, 1, 0], [1, 0, 0])
    assert s["wins"] == s["losses"] == s["ties"] == 1
    assert s["delta"] == 0


def test_synchronous_spines_and_partial_tie(tmp_path):
    f = tmp_path / "mini.krn"
    f.write_text(
        "**kern\t**kern\t**kern\t**kern\n"
        "*staff4\t*staff3\t*staff2\t*staff1\n"
        "*M1/4\t*M1/4\t*M1/4\t*M1/4\n"
        "*\t*^\t*\t*\n"
        "4C\t4G\t4d\t4a 4f\t[4cc\n"
        "*\t*v\t*v\t*\t*\n"
        "==\t==\t==\t==\n"
    )
    result = kern(f, panel=True)
    assert result["Violin I"]["clipped_tie"]
    assert [n[2] for n in result["Viola"]["notes"]] == [55, 62]
    assert len(result["Violin II"]["notes"]) == 2
    with pytest.raises(ValueError, match="Asynchronous"):
        normalize_spines([["**kern"], ["*^"], ["4c", "."]])
