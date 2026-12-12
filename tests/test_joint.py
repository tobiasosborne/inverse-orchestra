"""Small controlled tests for score moves, posterior support, and score-to-PCM linkage."""

import xml.etree.ElementTree as ET

import mido
import numpy as np

from joint.audio import sounding
from joint.score import Site, solve
from orchestra.evidence import Event
from orchestra.export import midi, xml
from orchestra.notation import Chord, Score
from orchestra.parts import PARTS
from orchestra.pulse import Grid


def small():
    grid = Grid(np.arange(5) * 0.24, np.array([0, 48]), set())
    records = [Site(0, 0.72, 69, 0.9, ((1, 69, 0.6), (0, 69, 0.4)), False, True)]
    rows = np.array(
        [[0, 36, 1, 69, 0, 18, -2.0, 0, 0.72, 1.0], [0, 36, 0, 69, 0, 18, -1.9, 0, 0.72, 1.0]]
    )
    D = np.ones((len(PARTS), 128, 1), "f")
    mix = np.full((24, 1), 0.6, "f")
    return grid, records, rows, D, mix


def test_waveform_can_overrule_a_wrong_staff():
    g, sites, rows, D, mix = small()
    sr = 16000
    t = np.arange(15360) / sr
    x = (
        0.72
        * np.cos(2 * np.pi * 440 * t)
        * np.clip(t / 0.029, 0, 1)
        * np.exp(-np.maximum(t - 0.72, 0) / 0.12)
    )
    audio = np.column_stack([x, x]).astype("f")
    profiles = np.zeros((len(PARTS), 128, 2, 40), "f")
    profiles[1, 69, :, 1] = 1  # first hypothesis only has the second harmonic
    profiles[0, 69, :, 0] = 1  # alternative has the correct waveform
    pcm = (audio, np.ones(24, "f"), profiles, np.zeros(len(PARTS), "f"), sr, 0.0)
    state = solve(g, sites, (mix, D), 3.0, table=(rows, np.array([0, 2], "i")), pcm=pcm)
    assert state.before.tolist() == [0]
    assert state.chosen.tolist() == [1]
    assert state.stats[3] < state.stats[0]
    assert state.stats[4] < state.stats[1] and state.stats[5] < state.stats[2]
    assert state.changes[0, 1] < 0
    assert np.isclose(state.off.sum() + state.probs.sum(), 1)


def test_doubling_across_sections_and_no_same_staff_duplicates():
    g, sites, r, D, mix = small()
    rows = r[[0, 0, 1]].copy()
    rows[:, 6] = -10
    s = solve(g, sites * 3, (mix, D), 3, table=(rows, np.arange(4, dtype="i")), draws=20)
    assert (s.chosen >= 0).sum() == 2 and s.chosen[2] >= 0
    assert np.all((s.draws[:, :2] >= 0).sum(1) <= 1)
    assert np.allclose(s.off + s.probs, 1)
    assert np.all(np.diff(s.energy()) <= 0.00001)


def test_symbolic_edit_changes_time_before_synthesis():
    g, _, _, _, _ = small()
    notes = np.array([[0, 24, 1, 69]])
    old = sounding(notes, g.times, np.ones(1), np.zeros((1, 2)))
    notes[0, 1] = 36
    new = sounding(notes, g.times, np.ones(1), np.zeros((1, 2)))
    assert np.allclose(old, [[0, 0.48]]) and np.allclose(new, [[0, 0.72]])


def test_eighth_pulse_and_detachment_round_trip(tmp_path):
    g = Grid(np.arange(4) * 0.35, np.array([0, 36]), set(), 8)
    note = Event(0.35, 0.52, 69, 8, 0.95, 0.8, detached=True)
    s = Score(g, {8: [Chord(12, 24, (note,))]}, 0, "major", {})
    xml(s, tmp_path / "s.xml", "Test", "Test", "Test")
    m = ET.parse(tmp_path / "s.xml")
    assert m.findtext(".//beat-type") == "8"
    assert m.findtext(".//divisions") == "24"
    assert m.find(".//staccato") is not None
    midi(s, tmp_path / "s.mid")
    active = [e for e in mido.MidiFile(tmp_path / "s.mid").tracks[1] if e.type.startswith("note_")]
    assert [a.time for a in active] == [240, 240]


def test_demo_follows_audio_at_both_octaves():
    from scripts.demo import PITCHES, infer, synthesize

    for hz, pitch in [(220, 57), (440, 69)]:
        result = infer(synthesize(hz))
        assert result.before.tolist() == [0]
        assert result.chosen.tolist() == [PITCHES.index(pitch)]
        score, _ = result.score({"env": np.ones(48)})
        assert [event.pitch for _, _, event in score.rows()] == [pitch]
