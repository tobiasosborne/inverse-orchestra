"""Portable score and synchronization checks, with no external instruments or recordings."""

import base64
import json
from io import BytesIO

import numpy as np
import soundfile as sf

from experiments.visiting import Ensemble, Hall, Profile, Recorder
from experiments.visiting.model import GROUPS, RATE
from scripts.visiting_listen import audio_files, encode, grid, scene
from scripts.visiting_piece import SEATS, TITLE, arrangement, compose
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Score


def test_new_score_roundtrip_and_performance_controls(tmp_path):
    score, book = compose()
    score.save(tmp_path / "score.json")
    loaded = Score.load(tmp_path / "score.json")
    controls = json.loads(json.dumps(book))
    plan = arrangement(loaded, controls)
    assert arrangement(score, book) == plan
    assert len(loaded.notes) == len(loaded.attacks) == 774
    assert len(loaded.chairs) == 18 and set(loaded.chairs) == set(SEATS.values())
    assert len(plan["solo"].tones) == 86
    assert len(plan["rolls"]) == 3
    assert plan["desks"][SEATS["Pizzicato"].code].articulation == "pizzicato"
    assert 45 < book["duration"] < 100
    assert len(loaded.bars) == 32
    assert {b.numerator for b in loaded.bars} == {3, 6}
    assert all(a.chair.part.low <= a.pitch <= a.chair.part.high for a in loaded.attacks)
    mapping = grid(loaded, book)
    assert len(mapping["notes"]) == 774
    assert all(0 <= a < b <= book["duration"] for _, a, b, *_ in mapping["notes"])
    assert set(plan["rolls"]) <= {(a.chair.code, w.start, a.pitch) for w, a in loaded.rows()}
    xml = write_musicxml(loaded, tmp_path / "concert.musicxml", title=TITLE)
    midi = write_midi(loaded, tmp_path / "score.mid")
    assert audit_musicxml(loaded, xml)["attacks"] == 774
    assert audit_midi(loaded, midi)["attacks"] == 774


def test_stems_and_lossless_offline_streams(tmp_path):
    t = np.arange(RATE) / RATE
    direct = np.zeros((len(GROUPS), RATE, 2), np.float32)
    direct[4] = 0.08 * np.sin(t[:, None] * 2 * np.pi * [262, 262])
    direct[1] = 0.06 * np.sin(t[:, None] * 2 * np.pi * [130, 131])
    config = Profile(
        Ensemble(balance_db=(0.0, -1.0, 0.0, 0.0, 1.0, 0.0)),
        Hall(1.42, 0.51),
        Recorder(air_db=2.0, side=0.3),
    )
    voice, band, error = scene(direct, config)
    assert not np.array_equal(voice, band)
    assert error < 1e-6
    receipt = audio_files(tmp_path, voice, band, 0.5)
    assert receipt["samples"] == RATE
    assert set(receipt["sha256"]) == {"solo", "orchestra", "ensemble"}
    for x in (voice, band):
        y, sr = sf.read(BytesIO(base64.b64decode(encode(x))), always_2d=True)
        assert y.shape == x.shape and sr == RATE
        np.testing.assert_allclose(x, y, atol=1.6e-5)
