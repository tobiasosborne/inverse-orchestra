"""Generated oscillator playback and note timing without recordings or network access."""

import mido
import numpy as np

from scripts.lied_listen import RATE, excerpt, export_midi, play, tone


def test_piano_and_vowel_are_reproducible_with_zero_edges():
    signal = tone(57, 0.55, 0.44)
    assert np.array_equal(signal, tone(57, 0.55, 0.44))
    assert signal[0] == signal[-1] == 0
    piano = tone(57, 0.55, 0.44, keyboard=True)
    assert piano[0] == piano[-1] == 0
    assert np.std(piano[: RATE // 8]) > np.std(piano[-RATE // 8 :])
    p = np.asarray([[0.0, 0.36, 57], [0.36, 0.6, 57], [0.64, 1.3, 61]])
    notes = excerpt(p, 0.20, 1.0)
    assert len(notes) == 3 and notes[0][0] == 0 and notes[-1][1] == 0.8
    waveform = play(notes, 0.8)
    assert waveform[0] == waveform[-1] == 0
    assert np.isclose(np.mean(waveform**2), 1)


def test_midi_keeps_a_same_pitch_rearticulation(tmp_path):
    out = tmp_path / "voice.mid"
    notes = np.array([[0.32, 0.56, 55, 0.8], [0.56, 1.28, 55, 0.9], [1.36, 2.1, 57, 0.7]])
    export_midi(notes, out)
    track = mido.MidiFile(out)
    t = 0
    events = []
    for msg in track:
        t += msg.time
        if msg.type in ("note_on", "note_off"):
            events.append((round(t, 3), msg.type, msg.note))
    assert events[1:3] == [(0.56, "note_off", 55), (0.56, "note_on", 55)]
    assert events[-1] == (2.1, "note_off", 57)
