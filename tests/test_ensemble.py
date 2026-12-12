"""Interchangeability, pitch and state checks using only procedural fixtures."""

from dataclasses import replace

import numpy as np
import pytest

from inverse.ensemble import Library, Note, Player
from orchestra.parts import PARTS
from scripts.players import CHAIR, SPLIT, run, session


def test_single_player_change_cannot_affect_companions():
    lib = Library()
    pair = {"high": Player("Violin"), "low": Player("Violin")}
    notes = [Note("high", p, i * 0.5, 0.35) for i, p in enumerate((76, 71, 65, 65))]
    notes.extend(Note("low", p, i * 0.5, 0.35) for i, p in enumerate((67, 71, 76, 76)))
    a = lib.render(notes, pair, 2.0)
    b = lib.render(notes, pair | {"high": Player("Oboe")}, 2.0)
    assert np.array_equal(a["low"], b["low"])
    assert not np.array_equal(a["high"], b["high"])
    assert np.isfinite(a["high"]).all()
    assert not np.array_equal(a["high"][12000:18500], a["low"][12000:18500])
    assert np.array_equal(a["high"][24000:36000], a["high"][36000:48000])
    assert not np.any(lib.render([], pair, 1.0)["low"])


def test_calibration_and_score_are_disjoint(tmp_path):
    notes, players = session()
    assert len(players) == 8 and len({p.family for p in players.values()}) == 7
    assert {n.chair for n in notes if n.start_s < SPLIT} == {CHAIR}
    assert {n.pitch for n in notes if n.start_s < SPLIT}.isdisjoint(
        n.pitch for n in notes if n.start_s >= SPLIT and n.chair == CHAIR
    )
    result = run(Library(), tmp_path)
    assert result["exact_replay"]
    fit = result["held_out"]
    for key in ("waveform", "spectrum"):
        assert fit["adapted"][key] < fit["shared"][key]


def test_fundamental_transposes_and_data_bank_is_immutable(tmp_path):
    data = np.zeros((len(PARTS), 128, 3, 2, 40), np.float32)
    data[..., 0] = 1
    path = tmp_path / "test.npz"
    np.savez(path, envelopes=data)
    lib = Library(path)
    original = Note("solo", 69, 0, 0.5)
    for pitch, frequency in [(69, 440), (81, 880)]:
        note = replace(original, pitch=pitch)
        y = lib.tone(note, Player("Violin", tilt_db_per_octave=2.0))
        peak = np.argmax(abs(np.fft.rfft(y, n=lib.sample_rate)))
        assert peak == frequency
    assert not lib.bank.flags.writeable
    assert np.array_equal(lib.bank, data)
    assert lib.metadata()["origin"].startswith("sha256:")


def test_reject_invalid_states_and_events():
    with pytest.raises(ValueError):
        Player("Violin", tilt_db_per_octave=np.nan)
    with pytest.raises(ValueError):
        Note("player", 60.5, 0, 0.5)
    with pytest.raises(ValueError):
        Library().render([Note("missing", 65, 0, 0.1)], {}, 1.0)
    with pytest.raises(ValueError):
        Library().render([Note("V", 65, 0.6, 0.6)], {"V": Player("Violin")}, 1.0)
