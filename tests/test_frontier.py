from types import SimpleNamespace

import mido
import pytest

from scripts.frontier_listen import plain, write_pitch_midi


def test_overlapping_same_keys_keep_every_pitched_attack(tmp_path):
    a = SimpleNamespace(
        notes=[(0, 0.5, 69, 55), (0.1, 0.4, 69, 40), (0.5, 1.1, 69, 80), (0.1, 0.3, 60, 90)],
        program=40,
        is_drum=False,
    )
    drum = SimpleNamespace(is_drum=True, program=0, notes=[(0.2, 0.3, 44, 90)])
    values = plain(SimpleNamespace(tracks=[a, drum]))
    assert values.shape == (4, 4) and (values[:, 3] == 40).all()
    target = tmp_path / "pitch.mid"
    assert write_pitch_midi(values, target) == 4
    midi = mido.MidiFile(target)
    assert midi.ticks_per_beat == 960 and len(midi.tracks) == 3
    heard = []
    for track in midi.tracks:
        opened = {}
        now = 0
        for event in track:
            now += event.time
            if event.type == "note_on":
                assert event.note not in opened
                opened[event.note] = now
            elif event.type == "note_off":
                heard.append((opened.pop(event.note) / 1920, now / 1920, event.note))
        assert not opened
    assert sorted(heard) == sorted(tuple(row[:3]) for row in values)
    with pytest.raises(FileExistsError):
        write_pitch_midi(values, target)


@pytest.mark.parametrize("row", [(0, 1.2, 60.1), (0, -0.2, 60), (0.3, 0.3000001, 60)])
def test_bad_onsets_and_pitches_fail_closed(tmp_path, row):
    with pytest.raises(ValueError):
        write_pitch_midi([row], tmp_path / "pitch.mid")
