"""No recorded material, existing bank or GPU is needed for these controls."""

import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.colours import Colours, blocks
from experiments.colours.material import MANIFEST, RATE, recordings
from experiments.colours.modal import BANDS, MODES, PITCHES, TIMES, VELOCITIES, VERSION, strokes
from experiments.colours.score import distance, measure
from experiments.library import Library, Note, Player
from experiments.library.features import N_BANDS, H
from experiments.library.learn import compile_bank
from symphony.performance import PerformanceConfig
from symphony.score import Attack, Bar, Chair, Score, Written


@pytest.fixture
def model(tmp_path):
    shape = np.zeros((128, 5, 2, len(H)))
    shape[..., 0] = 1
    noise = np.zeros((128, 5, 2, N_BANDS))
    controls = np.broadcast_to([0.035, 0.10, 1, 5.4, 8, 0.35, 0, 0], (128, 5, 8))
    voices = [
        (name, {}, shape, noise, controls) for name in ("Piccolo", "Harp", "Harp bass", "Viola")
    ]
    compile_bank(tmp_path / "pitched.npz", voices)
    width = 1 + MODES + (MODES + len(BANDS) - 1) * len(TIMES)
    drum = np.full((len(PITCHES), len(VELOCITIES), width), -64.0, np.float32)
    drum[:, :, 0] = np.linspace(-8, 8, 5)
    drum[:, :, 1 : 1 + MODES] = 1 + 0.5 * np.arange(MODES)
    grid = drum[:, :, 1 + MODES :].reshape(len(PITCHES), 5, len(TIMES), -1)
    grid[..., 0] = -16 * TIMES
    grid[..., 1] = -17 * TIMES + 3
    grid[..., MODES + 3] = -120 * TIMES - 18
    meta = {"version": VERSION, "voices": ["Timpani", "Snare"]}
    np.savez(tmp_path / "drums.npz", metadata=json.dumps(meta), Timpani=drum, Snare=drum[:1])
    return Colours(tmp_path)


def test_pitches_and_layers_are_disjoint():
    rows = recordings(True)
    evaluation = recordings(False)
    assert len(rows) == 150 and len(evaluation) == 189
    assert len({r.sha256 for r in rows + evaluation}) == 339
    for family in ("Timpani", "Harp", "Piccolo"):
        training = {r.pitch for r in rows if r.instrument == family}
        held = {r.pitch for r in evaluation if r.instrument == family and r.split == "pitch"}
        assert training and held and training.isdisjoint(held)
    assert all(r.velocity != 80 for r in rows if r.instrument == "Timpani")
    assert not any(r.source in ("folk", "roll", "timp1") for r in rows)
    manifest = json.loads(MANIFEST.read_text())
    assert len({r[2] for r in manifest["rows"]}) == 383
    assert all(len(s) == 40 for s in manifest["revisions"].values())


def test_independent_frequency_modes_and_decay(model):
    player = Player("Timpani", motion_scale=0, noise_scale=0)
    note = Note("kettle", 45, 0.0, 1.4)
    profile = model.drums.response(note, player)
    assert profile.frequencies[:2].tolist() == [110, 165]
    y = model.tone(note, player)
    mag = abs(np.fft.rfft(y[:RATE] * np.hanning(RATE)))
    assert mag[165] > 20 * mag[220]
    rounded = model.tone(note, player, variant="integer")
    m = abs(np.fft.rfft(rounded[:RATE] * np.hanning(RATE)))
    assert m[220] > 20 * m[165]
    assert np.std(y[: RATE // 5]) > 3 * np.std(y[RATE : RATE + RATE // 5])
    assert np.std(model.tone(replace(note, velocity=106), player)) > np.std(y)
    assert np.array_equal(model.tone(note, player), y)
    assert y[0] == y[-1] == 0


def test_roll_and_normal_routes(model):
    command = Note("two sticks", 45, 0.2, 0.65, 44, end_velocity=108)
    player = Player("Timpani")
    pattern = strokes(command, player, 12)
    assert 7 <= len(pattern) <= 9 and pattern[-1][0].velocity > pattern[0][0].velocity
    assert all(n.start_s + n.duration_s == pytest.approx(0.85) for n, _ in pattern)
    y = model.tone(command, player, roll_hz=12)
    assert y[0] == y[-1] == 0
    assert np.array_equal(y, model.tone(command, player, roll_hz=12))
    assert not np.array_equal(y, model.tone(command, player, roll_hz=12, variant="fallback"))
    assert np.array_equal(
        model.tone(replace(command, pitch=38), Player("Snare")),
        model.tone(replace(command, pitch=38), Player("Percussion")),
    )
    with pytest.raises(ValueError):
        model.tone(command, player, roll_hz=30)
    with pytest.raises(ValueError):
        model.tone(command, Player("Piccolo"), roll_hz=12)


def test_band_score_and_harmonic_drop_in(model, tmp_path):
    lib = Library(tmp_path / "pitched.npz")
    assert lib.instruments == ("Piccolo", "Harp", "Harp bass", "Viola")
    n = Note("wind", 90, 0.0, 1.7)
    y = model.tone(n, Player("Piccolo"))
    assert y[0] == y[-1] == 0
    a = measure(y)
    assert max(distance(a, measure(y * 0.3)).values()) < 0.0001
    assert distance(a, measure(model.tone(replace(n, pitch=78), Player("Piccolo"))))["body"] > 0.5


def test_adapter_keeps_resonance_across_a_block_boundary(model):
    chair = Chair(7)
    bar = Bar(0, 96, 4, 4)
    score = Score(
        (bar,),
        ((0, 0.12), (96, 2.52)),
        (Attack(0.12, 1.22, 45, chair, 75, 1, 1), Attack(1.32, 2.45, 50, chair, 89, 1, 1)),
        (Written(0, 0, 48), Written(1, 48, 96)),
    )
    c = PerformanceConfig(preset="solo", max_workers=1, block_seconds=0.5)

    def take(config):
        windows = list(blocks(score, model, config, rolls={(chair.code, 48, 50): 12.0}))
        stems = np.concatenate([next(iter(w.dry.values())) for w in windows])
        return (
            stems,
            np.vstack([w.audio for w in windows]),
            [r for w in windows for r in w.decisions],
        )

    dry, audio, rows = take(c)
    reference, other, events = take(replace(c, block_seconds=1.5))
    assert rows == events and len(rows) == 2 and rows[-1]["roll_hz"] == 12.0
    assert rows[0]["voice"] == "modes/Timpani"
    assert np.array_equal(dry, reference) and np.isfinite(audio).all()
    np.testing.assert_allclose(audio, other, atol=2e-6)
