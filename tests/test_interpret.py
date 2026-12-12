"""Small synthetic performances, independent of the evaluation recordings."""

import json

import numpy as np

from orchestra.evidence import Event
from orchestra.interpret import _compound, _pulse, interpret
from orchestra.notation import Chord, Score, tokens
from orchestra.pulse import FPS, Grid, Q


def _performance(beats, downbeats, lengths, pulse=0.6):
    """Deliberately assign the decoder one provisional quarter per chord."""
    onset = 0.2 + pulse * np.asarray(beats)
    n = len(beats)
    logits = np.full((2, int((onset[-1] + 4) * FPS)), -7.0)
    for beat in range(int(beats[-1]) + 1):
        t = round((0.2 + beat * pulse) * FPS)
        logits[0, t] = 4
        if beat in downbeats:
            logits[1, t] = 6
    parts = {4: [], 8: []}
    audit = []
    for instrument, pitch in zip(parts, (68, 56)):
        for j, (time, duration) in enumerate(zip(onset, lengths)):
            note = Event(float(time), float(time + duration * pulse), pitch, instrument, 1, 1)
            parts[instrument].append(Chord(j * Q, (j + 1) * Q, (note,)))
            audit.append({"part": str(instrument), "tick": j * Q, "pitch": pitch, "source": "main"})
    grid = Grid(np.r_[onset, onset[-1] + pulse], np.asarray([0, n * Q]), set())
    info = {"pulse_seconds": pulse, "attacks": audit, "parts": ["4", "8"]}
    return Score(grid, parts, 0, "minor", {}), info, {"beat": logits}


def test_pulse_uses_supported_slower_level():
    beat = np.full((2, 400), -2.0)
    beat[0, 10::40] = 4.0
    assert _pulse(beat, 0.4) == 0.8


def test_pickup_terminal_balance_and_identity():
    score, info, d = _performance(range(12), [1, 5, 9], [0.9] * 11 + [3])
    output, audit = interpret(score, info, d)
    assert audit["pickup_ticks"] == Q
    assert audit["meters"] == [[4, 4]] * 4
    assert audit["fermatas"] == [11 * Q]
    assert audit["interpretation"]["terminal_rest_ticks"] == Q
    assert output.grid.bars.tolist() == [0, Q, 5 * Q, 9 * Q, 13 * Q]
    assert all(x is y for (_, _, x), (_, _, y) in zip(score.rows(), output.rows()))
    assert "meters" not in info
    json.dumps(audit)


def test_rest_and_consistent_evidence():
    score, info, d = _performance(
        [0, 1, 2, 3, 6, 7, 8, 9], [0, 3, 6, 9], [0.9, 0.9, 0.9, 2, 0.9, 0.9, 0.9, 3]
    )
    output, audit = interpret(score, info, d)
    assert audit["meters"] == [[3, 4]] * 4
    assert audit["fermatas"] == [3 * Q, 9 * Q]
    assert all(line[3].b == 5 * Q for line in output.parts.values())
    assert all(line[4].a == 6 * Q for line in output.parts.values())
    assert all(line[4].a == 4 * Q for line in score.parts.values())
    assert {row["tick"] for row in audit["attacks"]} == {c.a for _, c, _ in output.rows()}
    assert np.all(np.diff(output.grid.times) > 0)
    for line in output.parts.values():
        rests = [t for t in tokens(line, output.grid, 3 * Q, 6 * Q, 0) if not t.chord]
        assert len(rests) == 1 and rests[0].duration == Q


def test_compound_bars_respect_phase_and_tempo():
    bars = [3 * Q * i for i in range(10)]
    signatures = [[3, 4]] * 9
    phrases = [{"onset_tick": i * Q, "entry_pickup": 0} for i in (0, 6, 15)]
    assert _compound(bars, signatures, phrases, 0.7) == (bars, signatures)
    grouped, actual = _compound(bars, signatures, phrases, 0.45)
    assert actual == [[6, 4], [9, 4], [6, 4], [6, 4]]
    assert grouped == [0, 6 * Q, 15 * Q, 21 * Q, 27 * Q]


def test_repeated_pattern_needs_a_matching_acoustic_peak():
    """A repeated figure can promote an unselected peak, not invent one."""
    score, info, data = _performance(range(24), [0, 4, 8, 12, 16, 20], [0.9] * 23 + [3])
    missing = 5
    info["parts"].append("9")
    solo = score.parts[9] = []
    for j in range(24):
        if j == missing:
            solo[-1].b += Q
            continue
        onset = score.grid.times[j]
        pitch = 57 + (j % 12)
        note = Event(onset, onset + 0.53, pitch, 9, 1, 1)
        solo.append(Chord(j * Q, (j + 1) * Q, (note,)))
        info["attacks"].append(
            {"part": "9", "tick": j * Q, "pitch": pitch, "source": "main", "row": j}
        )
    onset = score.grid.times[missing]
    data.update(meta=np.array([[onset, onset + 0.52, 48, 0, 0.38]]), repair=np.zeros(1))
    first, _ = interpret(score, info, data)
    assert len(first.parts[9]) == len(solo)
    data["meta"][0, 2] = 57 + missing
    second, audit = interpret(score, info, data)
    assert len(second.parts[9]) == len(solo) + 1
    assert second.parts[9][missing].a == missing * Q
    assert any(row["source"] == "repeat peak" for row in audit["attacks"])


def test_phrase_vote_is_stable_across_long_refrains():
    from orchestra.interpret import Phrase, _phrase_vote

    def span(beats):
        signal = np.full(beats, -3.0)
        signal[1::4] = 4
        return Phrase(0, beats - 1, np.arange(beats) * Q, signal, 2.0, 3.0)

    candidate = _phrase_vote([span(8), span(16), span(8), span(16)])
    assert candidate == ([(4, 1)] * 4, [1, 1, 1])
    assert _phrase_vote([span(8)]) is None


def test_repeated_alternative_requires_better_acoustics():
    from orchestra.interpret import _repetitions

    rows = {}
    parts = {}
    onsets = np.arange(24) * 0.6
    for part in range(3):
        parts[part] = []
        for j, t in enumerate(onsets):
            p = 77 - 12 * part + j % 12
            if j == 9 and part == 2:
                p += 2
            n = Event(t, t + 0.55, p, part, 0.7, 0.35)
            parts[part].append(Chord(j * Q, (j + 1) * Q, (n,)))
            rows[id(n)] = {"source": "main", "row": j, "part": str(part), "pitch": p, "tick": j * Q}
    d = {"meta": np.array([[onsets[9], onsets[9] + 0.55, 62, 0, 0.7]]), "repair": np.array([0.3])}
    edits = []
    _repetitions(parts, rows, d, 0.6, onsets, np.arange(24) * Q, edits, [12 * Q])
    assert not edits
    d["repair"][0] = 0.95
    _repetitions(parts, rows, d, 0.6, onsets, np.arange(24) * Q, edits, [12 * Q])
    assert parts[2][9].notes[0].pitch == 62
    assert edits[0]["rule"] == "repeat alternative"
