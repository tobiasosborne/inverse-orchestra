"""The example composition and browser encoder do not require a fitted instrument."""

import base64
import json
from io import BytesIO

import numpy as np
import soundfile as sf

from scripts.cantabile_listen import COUNTS, SEATS, encode, lines, piece
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Score


def test_vowel_ledger_matches_score_and_exports(tmp_path):
    score, controls = piece()
    score.save(tmp_path / "score.json")
    saved = Score.load(tmp_path / "score.json")
    expected = lines(score, controls)
    assert lines(saved, json.loads(json.dumps(controls))) == expected
    assert len(saved.bars) == 24 and len(saved.notes) == 191 and len(saved.chairs) == 5
    assert sum(COUNTS.values()) == 18
    assert set(expected) == set(SEATS)
    assert {k: len(line.tones) for k, line in expected.items()} == {
        "Solo": 58,
        "S": 35,
        "A": 34,
        "T": 35,
        "B": 29,
    }
    assert len({line.tones[0].start_s for line in expected.values()}) == 5
    xml = write_musicxml(score, tmp_path / "concert.musicxml")
    midi = write_midi(score, tmp_path / "score.mid")
    assert audit_musicxml(score, xml)["attacks"] == len(saved.notes)
    assert audit_midi(score, midi)["attacks"] == len(saved.notes)


def test_stereo_offline_player_codec():
    t = np.arange(4096) / 24000
    y = 0.32 * np.sin(2 * np.pi * t[:, None] * [220, 392])
    audio, sr = sf.read(BytesIO(base64.b64decode(encode(y))), always_2d=True)
    assert sr == 24000 and audio.shape == y.shape
    np.testing.assert_allclose(audio, y, atol=1.6e-5)
