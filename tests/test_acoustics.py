"""Small, asset-free checks of the static studio and the waveform objective."""

import json
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest
import soundfile as sf

from experiments.acoustics import (
    ChairTone,
    DryTake,
    Profile,
    Search,
    dry,
    fit,
    measure,
    mix,
    perform,
)
from experiments.acoustics.controls import rotate_phase, rotate_players, shift_target
from experiments.acoustics.loss import Criterion, read_audio
from experiments.acoustics.music import answers
from experiments.acoustics.stage import Basis
from symphony.performance import PerformanceConfig, RoomConfig, render_window, score_digest


def tones(frequency=440, *, n=15000):
    t = np.arange(n) / 8000
    pulse = np.sin(np.pi * t) ** 4
    first = (
        0.1
        * pulse
        * (np.sin(2 * np.pi * frequency * t) + 0.4 * np.sin(2 * np.pi * 2.7 * frequency * t))
    )
    second = 0.12 * (1 - pulse) * np.sin(2 * np.pi * 1.52 * frequency * t)
    return DryTake.from_chairs({"S08D01": first, "S08D02": second}, 8000)


def scene():
    return Profile(
        RoomConfig(seating="american", wet=0.54, hall_width=0.73),
        -2.8,
        1.3,
        (ChairTone("S08D01", 4.0, -3.5), ChairTone("S08D02", -4.0, 3.5)),
    )


def test_studio_serialization_and_silent_chairs(tmp_path):
    p = scene()
    dest = tmp_path / "replay.json"
    p.save(dest)
    restored = Profile.load(dest)
    assert p == restored
    assert len(dest.read_bytes()) < 2048
    assert p.coefficients("S04D01") == replace(p, chairs=()).coefficients("S04D01")
    np.testing.assert_array_equal(mix(tones(), p), mix(tones(), restored))
    with pytest.raises(FileExistsError):
        p.save(dest)
    with pytest.raises(ValueError):
        Profile.from_dict({**json.loads(dest.read_text()), "residual": [0]})
    with pytest.raises(ValueError):
        replace(p, chairs=(p.chairs[0], p.chairs[0]))
    with pytest.raises(ValueError):
        ChairTone("S08D01", float("nan"))


def test_native_stage_and_window_preroll():
    score = answers()
    before = score_digest(score)
    cfg = PerformanceConfig(sample_rate=12000, preset="solo", max_workers=1, block_seconds=1.5)
    room = scene().room
    take = dry(score, cfg, start_s=5, end_s=6.5)
    fresh = render_window(score, 5, 6.5, replace(cfg, room=room)).mix
    assert take.score_sha256 == before
    assert take.samples == 18000
    np.testing.assert_allclose(mix(take, Profile(room=room)), fresh, atol=2e-6)
    varied = perform(score, scene(), cfg, start_s=5, end_s=6.5)
    np.testing.assert_array_equal(mix(take, scene()), varied)
    assert score_digest(score) == before
    assert np.max(abs(fresh - varied)) > 1e-4


@pytest.mark.parametrize("seating", ("american", "european"))
def test_grouped_basis_commutes_with_spatializer(seating):
    original = tones()
    take = replace(original, origin=4000, preroll=3000)
    p = replace(scene(), room=replace(scene().room, seating=seating), chairs=scene().chairs[:1])
    cache = Basis(take, p.room, ["S08D01"])
    np.testing.assert_allclose(cache.render(p), mix(take, p), atol=1.0e-6)
    with pytest.raises(ValueError):
        cache.render(scene())
    with pytest.raises(ValueError):
        cache.render(replace(p, room=replace(p.room, wet=0.20)))


def test_literal_signed_loss_and_shift_controls():
    take = tones()
    x = mix(take)
    exact = measure(x, x, take.sample_rate)
    flip = measure(x, -x, take.sample_rate)
    assert exact.hybrid == 0
    assert flip.nmse == pytest.approx(4)
    assert flip.signed == pytest.approx(2)
    assert flip.power == 0
    assert flip.correlation == pytest.approx(-1)
    assert np.max(abs(x - shift_target(x))) > 0
    np.testing.assert_allclose(
        abs(np.fft.rfft(x, axis=0)), abs(np.fft.rfft(shift_target(x), axis=0)), rtol=2e-5, atol=1e-4
    )
    shifted = rotate_phase(take, 152)
    for k, s in take.stems.items():
        np.testing.assert_allclose(
            abs(np.fft.rfft(s)), abs(np.fft.rfft(shifted.stems[k])), atol=2.0e-4, rtol=2e-5
        )


def test_bounded_search_and_fresh_tones():
    demo = tones()
    truth = scene()
    result = fit(demo, mix(demo, truth), settings=Search(rounds=4))
    assert result.evaluations > 50
    assert all(a["cost"] >= b["cost"] for a, b in pairwise(result.trace))
    assert result.final_cost < result.initial_cost / 4
    assert result.profile.room.seating == "american"
    assert sum(c.gain_db for c in result.profile.chairs) == pytest.approx(0, abs=1e-7)
    other = tones(589)
    target = mix(other, truth)

    def score(p):
        return measure(target, mix(other, p), other.sample_rate).hybrid

    assert score(result.profile) < score(result.level_only)
    assert score(result.profile) < score(rotate_players(result.profile))


def test_coherence_weight_comes_from_the_initial_mix():
    take = tones(n=8000)
    x = mix(take)
    cfg = Search(rounds=1, max_chairs=0, fit_room=False, fit_color=False)
    assert fit(take, x, settings=cfg).signed_weight == pytest.approx(0.22)
    assert fit(take, -x, settings=cfg).signed_weight == pytest.approx(0.01)


def test_audio_slices_and_alignment(tmp_path):
    t = tones()
    x = mix(t)
    path = tmp_path / "sample.wav"
    sf.write(path, x, t.sample_rate, subtype="FLOAT")
    np.testing.assert_array_equal(read_audio(path, t.sample_rate, 40, 1200), x[40:1240])
    with pytest.raises(ValueError):
        read_audio(path, t.sample_rate, 40, t.samples)
    with pytest.raises(ValueError):
        Criterion(np.zeros((4000, 2)), t.sample_rate)
    with pytest.raises(ValueError):
        fit(t, x[:-1])
    with pytest.raises(ValueError):
        DryTake.from_chairs({"S08D01": [np.nan]}, 8000)


def test_original_scores_roundtrip(tmp_path):
    from experiments.acoustics.music import calls, crossing_light
    from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
    from symphony.score import Score

    for generate in (calls, answers, crossing_light):
        score = generate()
        folder = tmp_path / generate.__name__
        folder.mkdir()
        ledger = folder / "ledger.json"
        score.save(ledger)
        assert score == Score.load(ledger)
        audit_midi(score, write_midi(score, folder / "score.mid"))
        audit_musicxml(score, write_musicxml(score, folder / "concert.musicxml"))


def test_native_search_and_basis_search_agree_on_tones():
    from experiments.acoustics.native import fit_reference

    take = tones(n=8000)
    target = mix(take, scene())
    settings = Search(rounds=2, fit_room=False)
    direct = fit_reference([(take, target)], settings=settings)
    cached = fit(take, target, settings=settings)
    assert direct.evaluations == cached.evaluations
    assert direct.final_cost == pytest.approx(cached.final_cost, abs=1e-6)
    assert direct.profile == cached.profile
