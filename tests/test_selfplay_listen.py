"""Audit playback timing, overlays and the offline codec using invented notes."""

import base64
from io import BytesIO

import mido
import numpy as np
import soundfile as sf

from scripts.selfplay_listen import RATE, compare, encode, lanes, midi


def test_overlaps_and_section_errors(tmp_path):
    reference = [[0.32, 0.66, 60, 8], [0.32, 0.57, 60, 0], [0.7, 1.0, 67, 1]]
    pred = np.array(
        [[0.33, 0.68, 60, 8, 2, 0.8], [0.32, 0.58, 60, 9, 2, 0.4], [0.59, 0.78, 60, 8, 5, 0.9]]
    )
    rows = compare(reference, pred)
    assert [r[-1] for r in rows] == [1, 2, 0]
    assert len(lanes(pred[pred[:, 3] == 8])) == 2
    path = tmp_path / "recovered.mid"
    midi(pred, path)
    out = mido.MidiFile(path)
    assert out.ticks_per_beat == 500 and len(out.tracks) == 4
    observed = []
    t = 0.0
    for msg in out:
        t += msg.time
        if msg.type == "note_on":
            observed.append((round(t, 3), msg.note))
    assert observed == [(0.32, 60), (0.33, 60), (0.59, 60)]


def test_offline_stereo_clock():
    x = np.arange(4096) / RATE
    audio = 0.35 * np.sin(2 * np.pi * x[:, None] * [250, 520])
    raw = base64.b64decode(encode(audio))
    restored, sr = sf.read(BytesIO(raw), always_2d=True)
    assert sr == RATE and restored.shape == audio.shape
    np.testing.assert_allclose(restored, audio, atol=0.000016)
