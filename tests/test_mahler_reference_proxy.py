"""Synthetic MIDI checks for the local audio/MIDI diagnostic."""

import mido

from scripts.mahler_reference_proxy import midi_roll


def test_proxy_collapses_unison_presence_and_skips_drum_tracks(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=100)
    tempo = mido.MidiTrack()
    tempo.append(mido.MetaMessage("set_tempo", tempo=500000))
    mid.tracks.append(tempo)
    pitched = mido.MidiTrack()
    pitched.append(mido.MetaMessage("track_name", name="Strings"))
    pitched.append(mido.Message("note_on", channel=0, note=60, velocity=70, time=0))
    pitched.append(mido.Message("note_on", channel=1, note=60, velocity=70, time=0))
    pitched.append(mido.Message("note_off", channel=0, note=60, time=40))
    pitched.append(mido.Message("note_off", channel=1, note=60, time=60))
    mid.tracks.append(pitched)
    drums = mido.MidiTrack()
    drums.append(mido.MetaMessage("track_name", name="DRUM"))
    drums.append(mido.Message("note_on", note=35, velocity=80))
    drums.append(mido.Message("note_off", note=35, time=100))
    mid.tracks.append(drums)
    path = tmp_path / "synthetic.mid"
    mid.save(path)
    roll = midi_roll(path)
    assert roll[:, 60].sum() > 0
    assert roll[:, 35].sum() == 0
    assert roll.sum() == roll[:, 60].sum()
