import xml.etree.ElementTree as ET

import numpy as np
import pytest

from orchestra.engrave import spell
from orchestra.evidence import Event, contexts
from orchestra.export import xml
from orchestra.grade import counts
from orchestra.notation import Chord, arrange, tokens
from orchestra.pulse import Grid, Q, make_grid


def test_pulse_and_bar():
    beat = np.full((2, 816), -8.0)
    beat[0, 5::25] = 5.0
    beat[1, 5::100] = 5.0
    e = [Event(t, t + 0.42, 62, 8, 0.97, 0.9) for t in np.arange(0.1, 16, 0.5)]
    g = make_grid(beat, e)
    assert np.allclose(g.times[:32], np.arange(0.1, 16, 0.5))
    assert np.all(np.diff(g.bars) == 4 * Q)
    assert np.isclose(g.time(g.tick(4.278)), 4.278)


def test_single_onset_and_empty():
    with pytest.raises(ValueError):
        make_grid(np.zeros((2, 25)), [])
    e = Event(0.1, 0.17, 60, 8, 0.99, 0.97)
    g = make_grid(np.zeros((2, 12)), [e])
    assert len(list(arrange([e], g, np.ones(12)).rows())) == 1
    graph, ctx = contexts(np.array([[0.1, 0.17, 60.0]]), np.ones((1, 1)), np.ones(1))
    assert graph.nnz == 0 and not ctx.any()


def test_tuplet_ties_and_rests(tmp_path):
    g = Grid(np.arange(9) * 0.5, np.array([0, 48, 96]), {1, 4})
    sustained = Event(0, 3.8, 60, 8, 1, 1)
    events = [
        sustained,
        Event(0.5, 0.665, 67, 8, 1, 1),
        Event(0.665, 0.831, 69, 8, 1, 1),
        Event(0.831, 1.0, 71, 8, 1, 1),
    ]
    s = arrange(events, g, np.ones(200))
    assert len(list(s.rows())) == 4
    for v in [0, 1]:
        for a, b in zip(g.bars, g.bars[1:]):
            bar = list(tokens(s.parts[8], g, a, b, v))
            assert sum(t.duration for t in bar) == b - a
    xml(s, tmp_path / "s.xml", "Example", "Test", "")
    root = ET.parse(tmp_path / "s.xml")
    assert root.findall(".//tuplet")
    assert (
        len(root.findall('.//tie[@type="start"]')) == len(root.findall('.//tie[@type="stop"]')) > 0
    )


def test_spelling_preserves_sounding_pitch():
    for k in range(-6, 7):
        for p in range(21, 109):
            step, alt, octave = spell(p, k)
            assert "c d ef g a b".index(step) + alt + 12 * (octave + 1) == p


def test_no_double_credit_or_octave_forgiveness():
    ref = np.array([[0.45, 1.3, 60, 8], [0.45, 1.3, 60, 9]])
    est = np.array([[0.55, 1.4, 60, 8], [0.45, 1.3, 72, 9]])
    assert counts(ref, est).tolist() == [1, 2, 2]
    assert counts(ref, est[:1], section=False).tolist() == [1, 1, 2]
    assert counts(ref, est, tol=0.05).tolist() == [0, 2, 2]
    assert counts(ref, np.empty((0, 4))).tolist() == [0, 0, 2]


def test_all_representable_boundaries_tile_without_gaps():
    g = Grid(np.arange(5), np.array([0, 48]), {2})
    s = g.slots()
    for a in s:
        for b in s[s > a]:
            notes = [Chord(a, b, (Event(a, b, 62, 8, 0.9, 0.9),))]
            bar = list(tokens(notes, g, 0, 48, 0))
            assert sum(t.duration for t in bar) == 48
            assert sum(t.duration for t in bar if t.chord) == b - a
            assert sum(t.tie_in for t in bar) == sum(t.tie_out for t in bar)
