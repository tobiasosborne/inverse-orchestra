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


def test_note_continuations_keep_stable_chairs():
    from experiments.quartet.links import pair_features, voices

    d = example()
    d["hidden"] = d["emb"] = np.ones((48, 8))
    x, src, dest = pair_features(d)
    assert np.isfinite(x).all() and (src < dest).all()
    notes = [
        Tone(
            i, i // 2 * 0.5, i // 2 * 0.5 + 0.45, 65 + (i % 2), 1, 1, i // 2 * 12, i // 2 * 12 + 12
        )
        for i in range(6)
    ]
    links = np.zeros((6, 6))
    links[np.arange(4), np.arange(2, 6)] = 5
    hints = np.array([[0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0]] + [[0.5, 0.5, 0, 0]] * 4)
    assignment = voices(notes, hints, links)
    assert [assignment[j] for j in range(6)] == [0, 1, 0, 1, 0, 1]


def test_articulations_do_not_change_midi_values():
    from experiments.quartet.accents import structure
    from experiments.quartet.rhythm import marked_grid, onset_examples, release_examples

    path = Path((3, 4), 4, 0.04 + np.arange(13) * 0.5)
    d = example()
    extra = structure(d, [path])
    assert np.isfinite(extra).all()
    x, i, j, grid = onset_examples(d, path)
    assert len(x) == len(i) == len(j) and np.isfinite(x).all()
    assert set(grid).issuperset({0, 3, 4, 8, 12, 16, 20, 21, 24})
    slots, beats = marked_grid(path, np.array([0, 4, 12, 24, 27]))
    assert beats == {0}
    assert set(slots[:8]) == {0, 4, 8, 12, 16, 20, 24, 27}
    values, rows, ends = release_examples(
        d, path, np.array([0]), np.array([0]), np.array([24]), slots
    )
    assert np.isfinite(values).all() and (ends <= 24).all() and (rows == 0).all()
    line = [Tone(i, i / 12, (i + 1) / 12, 65 + i, 1, 1, 2 * i, 2 * i + 2) for i in range(6)]
    score, _ = assemble(path, [line, [], [], []], beats)
    edition = QuartetEdition(score, path, d["env"])
    triplets = [v for v in edition.notes[IDS[0], 0] if v.tuplet]
    assert len(triplets) == 6 and {t.denom for t in triplets} == {16}


def test_grouped_choice_and_onset_padding():
    from experiments.quartet.council import Choice, add_edge

    x = [np.array([[0, 1], [0, 2], [0, 0]], float), np.array([[1, 4], [1, 1]], float)]
    labels = [np.array([0.1, 0.91, 0]), np.array([0.8, 0.4])]
    rank = Choice.learn(x, labels)
    assert [int(rank.scores(m).argmax()) for m in x] == [1, 0]
    d = example()
    d["meta"][:, 0] += 0.5
    d["hidden"] = d["emb"] = np.ones((48, 8))
    edge = {k: v.copy() for k, v in d.items() if isinstance(v, np.ndarray)}
    edge["meta"][0, :2] = [-0.02, 0.37]
    padded = add_edge(d, edge)
    assert len(padded["meta"]) == 49 and len(d["meta"]) == 48
    assert padded["meta"][-1, 0] == 0 and edge["meta"][0, 0] < 0
