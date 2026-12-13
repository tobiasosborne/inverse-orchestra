"""Small deterministic fitting, archive and export checks without network or raw recordings."""

import io
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from experiments.colours.learn import modal_grid, pitched
from experiments.colours.material import RATE
from experiments.colours.modal import BANDS, MODES, PITCHES, TIMES, VELOCITIES
from experiments.library.features import hz
from scripts import colours_piccolo
from scripts.colours_listen import matched, miniature
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Score


def test_decay_and_pitch_interpolate_across_missing_tones():
    # Simulate the same instrument at two pitches and two levels.
    t = np.arange(2 * RATE) / RATE
    drum, harp = [], []
    for p in (43, 47):
        for v in (44, 116):
            phase = 2 * np.pi * hz(p) * t
            root = np.sin(phase)
            strike = (v / 80) * (root * np.exp(-1.6 * t) + np.sin(1.48 * phase) * np.exp(-3.2 * t))
            drum.append((SimpleNamespace(instrument="Timpani", pitch=p, velocity=v), strike))
            pluck = (v / 80) * np.exp(-2 * t) * (root + 0.3 * np.sin(2 * phase))
            harp.append((SimpleNamespace(instrument="Harp", pitch=p, velocity=v), pluck))
    grid = modal_grid(drum)
    assert grid.shape == (
        len(PITCHES),
        len(VELOCITIES),
        1 + MODES + (MODES + len(BANDS) - 1) * len(TIMES),
    )
    row = grid[45 - PITCHES[0]]
    assert row[-1, 0] > row[0, 0]
    ratios = row[2, 1 : MODES + 1]
    strength = row[2, MODES + 1 :].reshape(len(TIMES), -1)
    first, second = sorted(np.argsort(-strength[2, :MODES])[:2])
    assert ratios[first] == pytest.approx(1, abs=0.02)
    assert ratios[second] == pytest.approx(1.48, abs=0.03)
    assert strength[5, second] < strength[5, first] - 6
    shape, _, controls = pitched(harp)
    assert shape[45, 2, 1, 0] > shape[45, 2, 1, 1]
    assert controls[45, 2, 7] == pytest.approx(17.37, abs=1.5)


def test_matching_and_invalid_material():
    wave = np.linspace(-1, 1, 1200)[:, None]
    x, y = matched(wave, -wave * 0.12)
    np.testing.assert_allclose(x, -y, atol=1e-7)
    assert np.max(abs(x)) <= 0.87
    assert np.mean(x * x) ** 0.5 == pytest.approx(0.085)
    for bad in (wave[:20], np.zeros_like(wave), wave * np.nan):
        with pytest.raises(ValueError):
            matched(wave, bad)


def test_score_validation_and_roll_ledger(tmp_path):
    score, rolls = miniature()
    score.save(tmp_path / "score.json")
    loaded = Score.load(tmp_path / "score.json")
    xml = write_musicxml(loaded, tmp_path / "concert.musicxml")
    midi = write_midi(loaded, tmp_path / "score.mid")
    assert audit_musicxml(loaded, xml)["attacks"] == 186
    assert audit_midi(loaded, midi)["attacks"] == 186
    assert len(loaded.bars) == 18 and len(loaded.chairs) == 8
    keys = {
        (loaded.attacks[n.attack].chair.code, n.start, loaded.attacks[n.attack].pitch)
        for n in loaded.notes
    }
    assert len(rolls) == 6 and set(rolls) <= keys


def test_zip_reader_limits_access_to_the_requested_records(monkeypatch, tmp_path):
    stream = io.BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("unused", b"unrequested" * 20000)
        z.writestr("chosen", b"target" * 100)
        offset = z.getinfo("chosen").header_offset
    data = stream.getvalue()
    index = data.index(b"PK\x01\x02")
    ranges = {"chosen": (offset, index), "index": (index, len(data))}
    for key, (a, b) in ranges.items():
        (tmp_path / key).write_bytes(data[a:b])
    monkeypatch.setattr(colours_piccolo, "SIZE", len(data))
    monkeypatch.setattr(colours_piccolo, "RANGES", ranges)
    monkeypatch.setattr(colours_piccolo, "fetch", lambda key: tmp_path / key)
    with ZipFile(colours_piccolo.Slices()) as z:
        assert z.read("chosen") == b"target" * 100
        with pytest.raises(OSError):
            z.read("unused")
