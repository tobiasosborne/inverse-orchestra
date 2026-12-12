"""Engraving invariants independent of named works and answer files."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from edition import engrave, intonation, phrasing, xml
from edition.check import read
from edition.notation import BB, CONCERT, Edition, F, Work, spelling, transposition
from orchestra.evidence import Event
from orchestra.notation import Chord, Score
from orchestra.pulse import Grid, Q


def note(a, b, p, k=2):
    return Chord(a, b, (Event(a / 24, b / 24, p, k, 0.98, 1.0),))


def test_diatonic_roles_survive_transposition():
    assert spelling(58, 2, "minor", F) == ("e", 1, 4)
    assert spelling(58, 0, "major", CONCERT, {2, 7, 10}) == ("b", -1, 3)
    assert spelling(58, 0, "major", BB, {2, 7, 10}) == ("c", 0, 4)
    assert spelling(68, 0, "dorian", CONCERT, {4, 8, 11}) == ("g", 1, 4)


def test_every_wind_transposition_roundtrips():
    for k in (0, 1, 2, 4, 5, 6, 17, 21, 22, 23, 24, 25, 26):
        tr = transposition(k, True)
        for fifths in range(-6, 7):
            assert (tr.key(fifths) * 7 - tr.shift - fifths * 7) % 12 == 0
            for pitch in range(36, 86):
                s, a, o = spelling(pitch, fifths, "minor", tr)
                assert 12 * (o + 1) + "c d ef g a b".index(s) + a == pitch + tr.shift


def test_pickup_meter_change_ties_and_fermata(tmp_path):
    g = Grid(np.arange(9) * 0.6, np.array([0, 12, 48, 96]), set())
    s = Score(g, {2: [note(0, 12, 60), note(12, 60, 62), note(60, 84, 64)]}, 0, "major", {})
    ed = Edition(
        s,
        {
            "meters": [(3, 4), (3, 4), (4, 4)],
            "pickup_ticks": 12,
            "fermatas": [12],
            "pulse_seconds": 0.6,
        },
        Work("Study"),
    )
    for transposed in (True, False):
        path = tmp_path / "test.musicxml"
        xml.write(ed, path, transposed)
        data = ET.parse(path)
        assert data.find("part/measure").get("implicit") == "yes"
        assert len(data.findall(".//time")) == 2
        assert len(data.findall(".//fermata")) == 1
        assert data.find(".//rest") is not None
        bars, events, shift = next(iter(read(path).values()))
        assert [(e["pitch"], e["duration"]) for e in events] == [(60, 12), (62, 48), (64, 24)]
        assert shift == (-2 if transposed else 0)
        assert [x[1] for x in bars] == [12, 36, 48]
        assert events[1]["fermata"]
        ly = engrave.source(ed, transposed)
        assert r"\time 3/4" in ly and r"\time 4/4" in ly and ly.count(r"\fermata") == 1


@pytest.mark.parametrize("shift", [-0.41, 0, 0.37])
def test_overtone_search(shift):
    sr = 44100
    event = Event(0, 0.41, 52, 6, 0.95, 1.0)
    phase = 2 * np.pi * 440 * 2 ** ((event.pitch + shift - 69) / 12) * np.arange(sr // 2) / sr
    x = sum(np.sin(phase * h) / h for h in range(1, 7))
    assert abs(intonation.deviation(x, sr, event, []) - shift * 100) <= 3


def test_compound_edition_preserves_all_onsets():
    g = Grid(np.arange(19) * 0.4, np.array([0, 108, 216]), set())
    notes = [note(t, t + Q, 60 + (t // Q) % 3) for t in range(0, 216, Q)]
    score = Score(g, {2: notes}, 0, "major", {})
    phrases = [{"onset_tick": t, "cadence_tick": t + 36} for t in (0, 72, 144)]
    info = {
        "interpretation": {"phrases": phrases, "edits": []},
        "meters": [[9, 4], [9, 4]],
        "pickup_ticks": 0,
    }
    phrasing.cadence_bars(score, info)
    assert score.grid.bars[-1] == 216
    assert [c.a for _, c, _ in score.rows()] == list(range(0, 216, Q))
    assert sum(m[0] * 12 for m in info["meters"]) == 216
