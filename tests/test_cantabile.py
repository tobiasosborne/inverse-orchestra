"""Small deterministic vowel voices. No corpus, fitted bank or network access."""

import json
from dataclasses import replace

import mido
import numpy as np
import pytest

from experiments.cantabile import Cantabile, Line, Player, Tone
from experiments.cantabile.analysis import RATE, measure, modulation
from experiments.cantabile.assess import errors, groups, signature
from experiments.cantabile.source import DEV, PEOPLE, TEST, metadata
from experiments.cantabile.voice import GRID, VERSION, norm_db, prior
from experiments.provenance import file_sha256
from symphony.score import Attack, Bar, Chair, Score, Written


@pytest.fixture
def bank(tmp_path):
    body = np.stack([norm_db(prior(i)) for i in range(2)])
    motion = np.broadcast_to([5.2, 58.0, 0.11], (2, 3, len(GRID), 3))
    archive = tmp_path / "voice.npz"
    np.savez(archive, body=body, motion=motion, metadata=json.dumps({"version": VERSION}))
    return Cantabile(archive, file_sha256(archive))


def test_source_separation_and_tags():
    assert len(PEOPLE) == 20 and len(TEST) == 5 and len(DEV) == 2
    assert not set(TEST) & set(DEV)
    assert all(PEOPLE[p] == role for p, role in zip(TEST, "SATBB", strict=True))
    row = metadata("FULL/female6/long_tones/pp/f6_long_pp_i.wav")
    assert row["role"] == "S" and row["vowel"] == "i"
    assert metadata("FULL/female6/excerpts/straight/f6_row_straight.wav") is None
    assert metadata("FULL/female2/scales/straight/f2_scales_straight_u(1).wav") is None


def test_tracking_and_modulation_at_low_pitch():
    t = np.arange(2 * RATE) / RATE
    voice = 55 * np.exp2(0.52 * np.sin(2 * np.pi * 5.1 * t) / 12)
    wave = np.sin(2 * np.pi * np.cumsum(voice) / RATE).astype("float32")
    data = measure(wave, expected=33)
    assert abs(np.median(data.pitch) - 33) < 0.08
    assert next(groups(data))[0] == 33
    depth, rate = modulation(52 * np.sin(2 * np.pi * 5.1 * np.arange(250) / 100))
    assert rate == pytest.approx(5.1, abs=0.03)
    assert depth == pytest.approx(52, abs=1.5)
    error, missing = errors(np.zeros(8), np.full((2, 16), np.nan))
    assert missing.all() and np.all(error == 45)


def test_connected_oscillator_does_not_restart(bank):
    single = Line("A", [Tone(0.0, 2.0, 57)])
    repeated = Line.from_notes("A", [[0, 1, 57, 0.8], [1, 2, 57, 0.3]], velocity=80)
    player = Player(motion_scale=0, breath_level=0)
    x = bank.solo(single, player=player)
    y = bank.solo(repeated, player=player)
    separated = bank.solo(repeated, player=player, detached=True)
    assert y[0] == y[-1] == 0
    assert len(list(bank.phrases(repeated))) == 1
    assert len(list(bank.phrases(repeated, detached=True))) == 2
    # After the pressure dip, both waveforms have the same carrier phase.
    lo, hi = int(1.25 * RATE), int(1.8 * RATE)
    np.testing.assert_allclose(x[lo:hi], y[lo:hi], atol=2e-6)
    assert np.std(y[lo:hi] - separated[lo:hi]) > 0.005
    assert np.std(y[RATE - 300 : RATE + 300]) < np.std(x[RATE - 300 : RATE + 300])
    assert np.array_equal(y, bank.solo(repeated, player=player))


def test_glide_vowel_and_swell(bank):
    line = Line(
        "S",
        [
            Tone(0.32, 1.3, 64, "i", 45, end_velocity=90),
            Tone(1.31, 2.4, 71, "a", 90, end_vowel="u"),
        ],
    )
    (knots,) = bank.phrases(line, player=Player(motion_scale=0))
    before = np.searchsorted(knots.time_s, 0.98)
    assert knots.vowels[before, 0] > 0
    assert knots.vowels[before, 2] > 0
    assert knots.vowels[-1, 4] == 1
    assert 330 < knots.f0_hz[before] < 494
    assert knots.gain[140] > knots.gain[30]
    assert knots.breaths and knots.breaths[0][1] < 0
    np.testing.assert_allclose(knots.vowels.sum(1), 1)
    y = bank.solo(line, seconds=2.7)
    assert np.isfinite(y).all() and len(y) == round(2.7 * RATE)
    assert np.std(y[: round(0.30 * RATE)]) > 0
    detached = Line("S", [line.tones[0], replace(line.tones[1], breath=True)])
    assert len(list(bank.phrases(detached))) == 2


def test_acoustic_template_and_pitch_resolution(bank):
    f, w = bank.template("T", 57, "a", 78)
    assert f[0] == pytest.approx(220)
    assert f[-1] < min(bank.sample_rate * 0.44, 10000)
    assert sum(w) == pytest.approx(1)
    assert not np.allclose(bank.template("T", 57, "i")[1], w)
    line = Line("T", [Tone(0.0, 2.2, 57, "a", 78)])
    y = bank.solo(line, variant="still")
    measured = signature(y, 57)
    assert measured[-2] > 30 and measured[-4] < 2.0
    assert np.argmax(measured[:10]) == np.argmax(w[:10])


def test_stereo_chairs_and_individual_variation(bank):
    parts = [
        Line(role, [Tone(0.15, 0.55, p, "o")])
        for role, p in zip("SATB", [72, 65, 57, 48], strict=True)
    ]
    y = bank.choir(parts, seconds=1.3, room=False, counts=2)
    assert y.shape == (31200, 2) and y.dtype == np.float32
    assert np.std(y[:, 0] - y[:, 1]) > 0.001
    assert np.array_equal(y, bank.choir(parts, seconds=1.3, room=False, counts=2))
    assert not np.array_equal(y, bank.choir(parts, seconds=1.3, room=False, counts=2, seed=64))
    assert not np.array_equal(y, bank.choir(parts, seconds=1.3, counts=2, room=True))
    long = Line("B", [Tone(0, 14, 47, "u")])
    (phrase,) = bank.phrases(long, chorus=True)
    assert len(phrase.breaths) >= 1


def test_written_and_midi_ingress(tmp_path):
    chair = Chair(12)
    score = Score(
        (Bar(0, 96, 4, 4),),
        ((0, 0.1), (96, 2.1)),
        (Attack(0.1, 2.1, 62, chair, 75, 1, 1),),
        (Written(0, 0, 96),),
    )
    part = Line.from_score("A", score, chair, "u")
    assert part.tones[0] == Tone(0.1, 2.1, 62, "u", 75)
    mid = mido.MidiFile(type=0, ticks_per_beat=500)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.extend(
        [
            mido.Message("note_on", time=100, note=62, velocity=75),
            mido.MetaMessage("set_tempo", tempo=1000000, time=0),
            mido.Message("note_off", time=1000, note=62, velocity=0),
        ]
    )
    path = tmp_path / "test.mid"
    mid.save(path)
    assert Line.from_midi("A", path, "u") == part


def test_malformed_commands_and_archive_fail_closed(bank, tmp_path):
    with pytest.raises(ValueError):
        Line("T", [Tone(0, 0.8, 53), Tone(0.4, 1, 55)])
    with pytest.raises(ValueError):
        Tone(0, 1, 57, "words")
    with pytest.raises(ValueError):
        Tone(0, 1, 57, velocity=128)
    with pytest.raises(ValueError):
        Cantabile(tmp_path / "voice.npz", "0" * 64)
    assert np.all(bank.solo(Line("T", []), seconds=0.5) == 0)
