from fractions import Fraction as F

import numpy as np
import pytest

from experiments.quartet.clock import Path, features
from experiments.quartet.events import IDS, assemble, estimate, staff_features
from experiments.quartet.export import QuartetEdition
from scripts.quartet_reference import read
from strings.audio import Tone


def example():
    a = 0.04 + np.repeat(np.arange(12), 4) * 0.5
    p = np.tile([76, 69, 60, 48], 12)
    m = np.zeros((len(a), 12))
    m[:, 0] = a
    m[:, 1] = a + 0.44
    m[:, 2] = p
    m[:, 4] = 0.85
    beat = np.full((2, 300), -8.0)
    beat[0, 2::25] = 5.0
    beat[1, 2::75] = 5.0
    return {
        "meta": m,
        "repair": np.ones(len(a)),
        "env": np.ones(300),
        "seconds": 6.0,
        "beat": beat,
        "shape": np.zeros((len(a), 24)),
        "instruments": np.array(["violin", "viola", "cello"]),
        "prob": np.full((len(a), 3), 0.25),
    }


def test_clock_lattice_and_timing():
    d = example()
    options, x = features(d)
    assert len(x) == len(options) > 20 and np.isfinite(x).all()
    same = [g for g in options if g.bars == 4 and g.meter == (3, 4) and len(g.times) == 13]
    assert len(same) == 1
    clock = same[0]
    assert np.all(np.diff(clock.times) > 0)
    np.testing.assert_allclose(clock.position(d["meta"][::4, 0]), np.arange(12), atol=0.11)
    assert np.isfinite(staff_features(d)).all()
    parts, _, triplets = estimate(d, clock, np.tile(np.eye(4), (12, 1)))
    assert not triplets and all(len(line) == 12 for line in parts)
    score, ledger = assemble(clock, parts, triplets)
    assert len(ledger) == 48 and set(score.parts) == set(IDS)
    assert {row[2] - row[1] for row in ledger} == {12}


def test_triplet_group_and_continuing_ties():
    path = Path((3, 4), 2, np.arange(7) * 0.5)
    parts = [
        [Tone(0, 0.01, 0.81, 68, 0.9, 0.9, 0, 20), Tone(1, 0.82, 1.3, 71, 0.9, 0.9, 20, 48)],
        [],
        [],
        [],
    ]
    score, _ = assemble(path, parts, {1})
    ed = QuartetEdition(score, path, np.ones(150))
    first = ed.notes[IDS[0], 0]
    triplets = [v for v in first if v.tuplet]
    assert [t.duration for t in triplets] == [4, 4, 4]
    assert triplets[0].tie_in and triplets[1].tie_in and not triplets[1].tie_out
    assert sum(t.duration for t in first) == 36
    assert sum(t.duration for t in ed.notes[IDS[1], 0]) == 36


def test_independent_subvoices_and_chord_ties(tmp_path):
    p = tmp_path / "case.krn"
    p.write_text(
        "**kern\t**kern\t**kern\t**kern\n"
        "*staff4\t*staff3\t*staff2\t*staff1\n"
        "*k[]\t*k[]\t*k[]\t*k[]\n"
        "*M2/4\t*M2/4\t*M2/4\t*M2/4\n"
        "*\t*^\t*\t*\n"
        "2C\t2G\t4d\t2a\t4cc [4ee\n"
        ".\t.\t4f\t.\t4dd 4ee]\n"
        "*\t*v\t*v\t*\t*\n"
        "==\t==\t==\t==\n"
    )
    tracks = read(p)
    assert len(tracks["Viola"]["notes"]) == 3
    assert tracks["Violin I"]["notes"][1][:3] == (F(0), F(2), 76)
    p.write_text(p.read_text().replace("2C", "4C"))
    with pytest.raises(ValueError, match="Inconsistent measure"):
        read(p)
