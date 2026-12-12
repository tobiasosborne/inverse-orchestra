from collections import Counter

import mido
import numpy as np
import pytest

from scripts.duet_readback import LEAD, compile_parts, schedule


def test_tempo_change_inside_held_chord_and_hand_identity(tmp_path):
    file = mido.MidiFile(ticks_per_beat=480)
    conductor = file.add_track("Pulse")
    conductor.append(mido.MetaMessage("set_tempo", tempo=600000))
    conductor.append(mido.MetaMessage("set_tempo", tempo=300000, time=480))
    for k, (staff, notes) in enumerate(
        [("Piano RH", [60, 64]), ("Violin", [64]), ("Piano LH", [48])]
    ):
        track = file.add_track(staff)
        for j, p in enumerate(notes):
            track.append(
                mido.Message("note_on", channel=k, note=p, velocity=65, time=0 if j else 240)
            )
        for j, p in enumerate(notes):
            track.append(mido.Message("note_off", channel=k, note=p, time=0 if j else 720))
    path = tmp_path / "score.mid"
    file.save(path)
    rows = schedule(path)
    assert Counter((k, p) for k, a, b, p, v in rows) == Counter(
        [(0, 64), (1, 60), (1, 64), (2, 48)]
    )
    np.testing.assert_allclose([(a, b) for k, a, b, p, v in rows], [[0.3, 0.9]] * 4)
    line, keys = compile_parts(rows)
    assert len(line) == 1 and len(keys) == 3
    assert line[0][0] == pytest.approx(0.3 + LEAD)
    assert keys[0][1] == pytest.approx(0.3 + LEAD)
    assert file.length == pytest.approx(max(b for _, _, b, _, _ in rows))


def test_repeated_key_releases_and_incomplete_notes(tmp_path):
    rows = [(1, 0, 0.4, 62, 70), (1, 0.42, 0.7, 62, 75)]
    _, keyboard = compile_parts(rows)
    assert keyboard[0][2] == pytest.approx(0.408)
    file = mido.MidiFile()
    track = file.add_track("Violin")
    track.append(mido.Message("note_on", note=67))
    path = tmp_path / "bad.mid"
    file.save(path)
    with pytest.raises(ValueError, match="Unclosed"):
        schedule(path)
