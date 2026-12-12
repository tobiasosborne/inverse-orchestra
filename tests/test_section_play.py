"""Asset-free tests for symphony.performance orchestral rendering API, CLI, caching & invariants."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from experiments.library.features import N_BANDS, H
from experiments.library.learn import compile_bank
from scripts.section_play import main as cli_main
from symphony.performance import (
    MAX_WORKERS_LIMIT,
    PERFORMANCE_VERSION,
    ConductorPlan,
    ConductorPoint,
    DeskSpec,
    OrchestraRenderer,
    PerformanceConfig,
    RenderToggles,
    RoomConfig,
    make_audition_score,
)
from symphony.performance import render_score as render_mix
from symphony.score import PPQ, Attack, Bar, Chair, Score, Written


def render_score(score, cfg, **kwargs):
    """Include dry stems for comparisons in this suite."""
    kwargs.setdefault("return_chair_stems", True)
    return render_mix(score, cfg, **kwargs)


@pytest.fixture
def toy_bank(tmp_path):
    """Compile a minimal asset-free iowa-v1 library bank containing Violin, pizzicato & Oboe."""
    shape = np.zeros((128, 5, 2, len(H)), np.float32)
    shape[..., 0] = 1.0
    shape[:, :, 0, 1] = 1.4
    shape[:, :, 1, 1] = np.linspace(0.25, 0.75, 5)
    shape[:, :, 1, 2] = np.linspace(0.10, 0.45, 5)
    noise = np.full((128, 5, 2, N_BANDS), 0.008, dtype=np.float32)
    controls = np.broadcast_to([0.07, 0.11, 5.0, 5.2, 1.0, 0.45, 0.0, 0.0], (128, 5, 8)).copy()
    controls[:, :, 6] = np.linspace(-6.0, 6.0, 5)
    pizz_controls = controls.copy()
    pizz_controls[:, :, 0] = 0.006
    pizz_controls[:, :, 1] = 0.25
    pizz_controls[:, :, 7] = 35.0
    oboe_shape = shape.copy()
    oboe_shape[:, :, 1, 2] = 0.9
    oboe_shape[:, :, 1, 3] = 0.5
    path = tmp_path / "toy_bank.npz"
    voices = [
        ("Violin", {"range": [55, 100]}, shape, noise, controls),
        ("Violin/pizzicato", {"range": [55, 100]}, shape, noise, pizz_controls),
        ("Oboe", {"range": [58, 91]}, oboe_shape, noise, controls),
    ]
    compile_bank(path, voices)
    return path


def _synthetic_ensemble_score(*, with_decoys: bool = False) -> Score:
    """Small multi-family synthetic Score covering Violin I & II, Cello, Oboe, Timpani & Harp."""
    Q = PPQ
    H_t = PPQ * 2
    W = PPQ * 4
    bars = (
        Bar(0, W, 4, 4, 0, "major"),
        Bar(W, 2 * W, 4, 4, 0, "major"),
    )
    clock = ((0, 0.10), (W, 2.10), (2 * W, 4.10))
    vln1 = Chair(8, 1)
    vln2 = Chair(8, 2)
    cello = Chair(10, 1)
    oboe = Chair(1, 1)
    timp = Chair(7, 1)
    harp = Chair(14, 1)

    # Pairs of (chair, tick_start, tick_stop, pitch, velocity, voice, detached, att_start, att_end)
    rows = [
        # Violin I: connected legato phrase + repeated bow-change
        (vln1, 0, H_t, 69, 82, 1, False, 0.14, 1.08),
        (vln1, H_t, W, 73, 86, 1, False, 1.13, 2.07),
        (vln1, W, W + H_t, 76, 90, 1, False, 2.15, 3.06),
        (vln1, W + H_t, 2 * W, 76, 84, 1, False, 3.12, 4.02),
        # Violin II: unison doubling with Violin I on bar 1 beat 1, then divisi in bar 2!
        (vln2, 0, H_t, 69, 80, 1, False, 0.15, 1.09),
        (vln2, H_t, W, 64, 78, 1, True, 1.14, 1.72),
        (vln2, W, 2 * W, 73, 82, 1, False, 2.12, 4.05),
        (vln2, W, 2 * W, 69, 78, 2, False, 2.12, 4.05),
        # Cello: bass foundation (fallback when toy_bank only has Violin & Oboe)
        (cello, 0, W, 45, 80, 1, False, 0.12, 2.06),
        (cello, W, 2 * W, 52, 82, 1, False, 2.11, 4.04),
        # Oboe: unison doubling with Violin I at bar 1 beat 1, then counter-melody
        (oboe, 0, H_t, 69, 80, 1, False, 0.16, 1.05),
        (oboe, W, 2 * W, 71, 78, 1, False, 2.14, 3.98),
        # Timpani & Harp: honest deterministic fallback families
        (timp, 0, Q, 45, 92, 1, True, 0.11, 0.55),
        (harp, W, W + H_t, 64, 74, 1, False, 2.12, 3.10),
    ]
    attacks = [
        Attack(a0, a1, p, c, v, 0.95, 0.90, i)
        for i, (c, _t0, _t1, p, v, _vc, _det, a0, a1) in enumerate(rows)
    ]
    notes = [
        Written(i, t0, t1, vc, det)
        for i, (_c, t0, t1, _p, _v, vc, det, _a0, _a1) in enumerate(rows)
    ]
    if with_decoys:
        # Unreferenced attacks MUST NEVER affect Mode 1 or Mode 2!
        attacks.extend(
            [
                Attack(0.20, 0.95, 84, vln1, 124, 0.30, 0.20, 900),
                Attack(1.50, 2.40, 60, oboe, 120, 0.25, 0.15, 901),
                Attack(2.50, 3.50, 50, timp, 125, 0.20, 0.10, 902),
            ]
        )
    return Score(bars=bars, clock=clock, attacks=tuple(attacks), notes=tuple(notes))


def _dominant_freq(signal: np.ndarray, sr: int, f_lo: float = 50.0, f_hi: float = 4000.0) -> float:
    n = len(signal)
    win = np.hanning(n)
    n_fft = max(16384, 1 << (n - 1).bit_length())
    mag = np.abs(np.fft.rfft(signal * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    sub_f = freqs[mask]
    sub_m = mag[mask]
    return float(sub_f[int(np.argmax(sub_m))])


def _first_onset_s(signal: np.ndarray, sr: int, thresh_frac: float = 0.15) -> float:
    win = max(16, round(0.01 * sr))
    env = np.sqrt(np.convolve(signal.astype(np.float64) ** 2, np.ones(win) / win, mode="same"))
    peak = float(np.max(env))
    idx = int(np.argmax(env >= peak * thresh_frac))
    return idx / sr


def test_versioned_config_roundtrip_and_validation(tmp_path):
    cfg = PerformanceConfig(
        mode="readback",
        sample_rate=16000,
        a4_hz=442.0,
        seed=77,
        preset="chamber_orchestra",
        desks={"S08D01": DeskSpec(section_size=4, articulation="pizzicato", gain_db=-1.5)},
        player_overrides={"S08D01:p01": {"tilt_db_per_octave": 1.5}},
        conductor=ConductorPlan((ConductorPoint(0, 1.0, 0.0), ConductorPoint(96, 0.92, 2.5))),
        room=RoomConfig(seating="american", wet=0.25),
        toggles=RenderToggles(gestures=False, timing_scale=0.5),
    )
    assert cfg.version == PERFORMANCE_VERSION
    rebuilt = PerformanceConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert rebuilt == cfg
    assert rebuilt.digest() == cfg.digest()

    with pytest.raises(ValueError):
        PerformanceConfig(version="inverse-orchestra/performance-999")
    with pytest.raises(ValueError):
        PerformanceConfig(mode="invalid")
    with pytest.raises(ValueError):
        PerformanceConfig(max_workers=MAX_WORKERS_LIMIT + 1)
    with pytest.raises(ValueError):
        PerformanceConfig(max_workers=0)
    with pytest.raises(FileNotFoundError):
        OrchestraRenderer(PerformanceConfig(bank_path=str(tmp_path / "missing.npz")))


def test_performance_mode_uses_only_selected_attacks_and_ignores_decoys(toy_bank):
    base = _synthetic_ensemble_score(with_decoys=False)
    with_decoys = _synthetic_ensemble_score(with_decoys=True)
    cfg = PerformanceConfig(
        mode="performance",
        sample_rate=16000,
        preset="chamber",
        bank_path=str(toy_bank),
        max_workers=1,
        toggles=RenderToggles(humanize_timing=False, room=False),
    )
    r_base = render_score(base, cfg)
    r_decoy = render_score(with_decoys, cfg)
    assert np.array_equal(r_base.mix, r_decoy.mix)
    for code in r_base.chair_stems:
        assert np.array_equal(r_base.chair_stems[code], r_decoy.chair_stems[code])

    # Changing score.clock MUST NOT change performance-mode timing!
    stretched_clock = replace(base, clock=((0, 0.10), (PPQ * 4, 3.50), (PPQ * 8, 7.00)))
    r_clock = render_score(stretched_clock, cfg)
    n_cmp = min(len(r_base.mix), len(r_clock.mix))
    # Compare dry stems over shared horizon: attack times did not move!
    for code in r_base.chair_stems:
        assert np.array_equal(r_base.chair_stems[code][:n_cmp], r_clock.chair_stems[code][:n_cmp])

    # Shifting a selected attack.start in Mode 1 DOES shift the acoustic onset!
    shifted_attacks = list(base.attacks)
    shifted_attacks[12] = replace(shifted_attacks[12], start=0.85, end=1.30)  # Timpani
    shifted = replace(base, attacks=tuple(shifted_attacks))
    r_shifted = render_score(shifted, cfg)
    t_orig = _first_onset_s(r_base.chair_stems["S07D01"], 16000)
    t_moved = _first_onset_s(r_shifted.chair_stems["S07D01"], 16000)
    assert abs(t_orig - 0.11) < 0.05
    assert abs(t_moved - 0.85) < 0.05


def test_readback_mode_ignores_attack_timing_and_follows_score_clock(toy_bank):
    base = _synthetic_ensemble_score(with_decoys=False)
    # Radically perturb attack.start, attack.end, confidence, affinity, source AND add decoys!
    perturbed_attacks = tuple(
        replace(
            a,
            start=round(0.01 + 0.03 * i, 4),
            end=round(0.05 + 0.03 * i, 4),
            confidence=0.11,
            affinity=0.22,
            source=500 + i,
        )
        for i, a in enumerate(base.attacks)
    ) + (Attack(0.3, 1.9, 88, Chair(8, 1), 126, 0.99, 0.99, 999),)
    perturbed = replace(base, attacks=perturbed_attacks)

    cfg = PerformanceConfig(
        mode="readback",
        sample_rate=16000,
        preset="chamber_orchestra",
        bank_path=str(toy_bank),
        max_workers=2,
    )
    r1 = render_score(base, cfg)
    r2 = render_score(perturbed, cfg)
    # Bit-for-bit identical: readback NEVER touches attack.start/end/confidence/affinity/source!
    assert np.array_equal(r1.mix, r2.mix)
    assert r1.manifest.mix_sha256 == r2.manifest.mix_sha256
    for code in r1.chair_stems:
        assert np.array_equal(r1.chair_stems[code], r2.chair_stems[code])

    # When use_score_velocities=False, even perturbing attack.velocity produces bit-identical audio!
    vel_changed = replace(
        base,
        attacks=tuple(
            replace(a, velocity=max(10, min(120, a.velocity + 25))) for a in base.attacks
        ),
    )
    cfg_novel = replace(cfg, toggles=replace(cfg.toggles, use_score_velocities=False))
    assert np.array_equal(
        render_score(base, cfg_novel).mix, render_score(vel_changed, cfg_novel).mix
    )

    # Moving score.clock DOES move readback onset timing!
    delayed = replace(base, clock=((0, 0.65), (PPQ * 4, 2.65), (PPQ * 8, 4.65)))
    cfg_rigid = replace(
        cfg,
        preset="chamber",
        toggles=RenderToggles(humanize_timing=False, phrase_timing=False, room=False),
    )
    t_a = _first_onset_s(render_score(base, cfg_rigid).chair_stems["S07D01"], 16000)
    t_b = _first_onset_s(render_score(delayed, cfg_rigid).chair_stems["S07D01"], 16000)
    assert (t_b - t_a) == pytest.approx(0.55, abs=0.04)


def test_pitch_accuracy_doublings_independent_violin_desks_and_divisi(toy_bank):
    score = _synthetic_ensemble_score()
    cfg = PerformanceConfig(
        mode="readback",
        sample_rate=16000,
        a4_hz=442.0,
        preset="chamber_orchestra",
        bank_path=str(toy_bank),
        max_workers=2,
        toggles=RenderToggles(
            humanize_tuning=False,
            humanize_vibrato=False,
            humanize_timbre=False,
            humanize_timing=False,
            phrase_timing=False,
            room=True,
        ),
        room=RoomConfig(seating="european", wet=0.0, early_level=0.0),
    )
    res = render_score(score, cfg, return_player_stems=True)
    # 1. Pitch accuracy at A4=442 Hz: Bar 1 beat 1 has A4 (MIDI 69 -> 442 Hz) on Vln I, Vln II, Oboe!
    sl = slice(round(0.35 * 16000), round(0.95 * 16000))
    for code in ("S08D01", "S08D02", "S01D01"):
        f_est = _dominant_freq(res.chair_stems[code][sl], 16000, 300.0, 600.0)
        assert f_est == pytest.approx(442.0, rel=0.012)
    # Fallback Cello plays A2 (MIDI 45 -> 110.5 Hz); fundamental or 2nd/3rd harmonic matches exactly.
    f_cello = _dominant_freq(res.chair_stems["S10D01"][sl], 16000, 80.0, 140.0)
    assert f_cello == pytest.approx(110.5, rel=0.015)

    # 2. Coincident doubling across Violin I, Violin II, Oboe: all 3 stems distinct & non-zero!
    assert not np.array_equal(res.chair_stems["S08D01"][sl], res.chair_stems["S08D02"][sl])
    assert not np.array_equal(res.chair_stems["S08D01"][sl], res.chair_stems["S01D01"][sl])

    # 3. Independent Violin desks spatial placement: European puts Vln I Left, Vln II Right!
    only_v1 = Score(
        bars=score.bars,
        clock=score.clock,
        attacks=(score.attacks[0],),
        notes=(Written(0, 0, PPQ * 2),),
    )
    only_v2 = Score(
        bars=score.bars,
        clock=score.clock,
        attacks=(score.attacks[4],),
        notes=(Written(0, 0, PPQ * 2),),
    )
    mix_v1_eu = render_score(only_v1, cfg).mix
    mix_v2_eu = render_score(only_v2, cfg).mix
    assert np.linalg.norm(mix_v1_eu[:, 0]) > np.linalg.norm(mix_v1_eu[:, 1]) * 1.4
    assert np.linalg.norm(mix_v2_eu[:, 1]) > np.linalg.norm(mix_v2_eu[:, 0]) * 1.4

    cfg_am = replace(cfg, room=replace(cfg.room, seating="american"))
    mix_v2_am = render_score(only_v2, cfg_am).mix
    assert np.linalg.norm(mix_v2_am[:, 0]) > np.linalg.norm(mix_v2_am[:, 1]) * 1.1

    # 4. Divisi on Violin II in Bar 2 (MIDI 73 = C#5 ~556.9 Hz AND MIDI 69 = A4 = 442.0 Hz):
    # Even players take C#5, odd players take A4!
    sl2 = slice(round(2.35 * 16000), round(3.85 * 16000))
    f_even = _dominant_freq(res.player_stems["S08D02:p00"][sl2], 16000, 380.0, 650.0)
    f_odd = _dominant_freq(res.player_stems["S08D02:p01"][sl2], 16000, 380.0, 650.0)
    assert f_even == pytest.approx(442.0 * 2 ** (4 / 12), rel=0.015)
    assert f_odd == pytest.approx(442.0, rel=0.015)


def test_section_distinct_players_toggles_and_physical_transitions(toy_bank):
    score = _synthetic_ensemble_score()
    cfg_full = PerformanceConfig(
        mode="readback",
        sample_rate=16000,
        preset="orchestra",
        bank_path=str(toy_bank),
        max_workers=2,
    )
    res_full = render_score(score, cfg_full, return_player_stems=True)
    # Violin I has 6 distinct players with low pairwise waveform correlation (no phase-locked chorus).
    v1_players = [res_full.player_stems[f"S08D01:p{i:02d}"] for i in range(6)]
    for i in range(6):
        assert np.max(np.abs(v1_players[i])) > 1e-3
        for j in range(i + 1, 6):
            assert not np.array_equal(v1_players[i], v1_players[j])
            corr = abs(float(np.corrcoef(v1_players[i], v1_players[j])[0, 1]))
            assert corr < 0.35

    # Every toggle produces an observable change when disabled!
    for flag in (
        "humanize_timing",
        "humanize_tuning",
        "humanize_vibrato",
        "humanize_timbre",
        "phrase_timing",
        "phrase_dynamics",
        "physical_transitions",
        "gestures",
        "room",
    ):
        alt_cfg = replace(cfg_full, toggles=replace(cfg_full.toggles, **{flag: False}))
        alt_res = render_score(score, alt_cfg)
        assert not np.array_equal(res_full.mix, alt_res.mix), f"Toggle {flag} had no audible effect"

    # Room=False leaves silence in late reverb tail region (well past final note release).
    dry_res = render_score(score, replace(cfg_full, toggles=replace(cfg_full.toggles, room=False)))
    tail_sl = slice(round(5.2 * 16000), round(6.5 * 16000))
    assert np.linalg.norm(res_full.mix[tail_sl]) > np.linalg.norm(dry_res.mix[tail_sl]) * 5.0

    # Physical legato transitions deliver a clean one-way pitch handoff (no smeared release tail
    # bleeding onto the incoming pitch) with a realistic gentle inflection instead of an overlap bulge.
    solo_cfg = PerformanceConfig(
        mode="readback",
        sample_rate=16000,
        preset="solo",
        bank_path=str(toy_bank),
        max_workers=1,
        toggles=RenderToggles(humanize_timing=False, phrase_timing=False, room=False),
    )
    solo_on = render_score(score, solo_cfg).chair_stems["S08D01"]
    solo_off = render_score(
        score, replace(solo_cfg, toggles=replace(solo_cfg.toggles, physical_transitions=False))
    ).chair_stems["S08D01"]
    sr = 16000
    after_sl = slice(round(1.14 * sr), round(1.24 * sr))

    def _pitch_leakage_ratio(seg: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=16384))
        freqs = np.fft.rfftfreq(16384, 1.0 / sr)
        e_old = float(spec[np.argmin(np.abs(freqs - 440.0))])
        e_new = float(spec[np.argmin(np.abs(freqs - 554.37))])
        return e_old / max(e_new, 1e-9)

    assert _pitch_leakage_ratio(solo_on[after_sl]) < _pitch_leakage_ratio(solo_off[after_sl]) * 0.25
    flank1 = float(np.sqrt(np.mean(solo_on[round(0.85 * sr) : round(1.00 * sr)] ** 2)))
    flank2 = float(np.sqrt(np.mean(solo_on[round(1.25 * sr) : round(1.45 * sr)] ** 2)))
    join_rms = float(np.sqrt(np.mean(solo_on[round(1.08 * sr) : round(1.13 * sr)] ** 2)))
    join_vs_flank_db = 20.0 * np.log10(join_rms / max(1e-9, 0.5 * (flank1 + flank2)))
    assert -6.0 <= join_vs_flank_db <= 0.5

    # Detached written note on Violin II (bar 1 beat 3-4) decays clearly earlier than connected note.
    v2_stem = render_score(score, solo_cfg).chair_stems["S08D02"]
    det_body = float(np.sqrt(np.mean(v2_stem[round(1.25 * sr) : round(1.55 * sr)] ** 2)))
    det_tail = float(np.sqrt(np.mean(v2_stem[round(1.90 * sr) : round(2.08 * sr)] ** 2)))
    assert det_tail < det_body * 0.25


def test_seed_reproducibility_worker_invariance_and_seed_effects(toy_bank):
    score = _synthetic_ensemble_score()
    cfg_w1 = PerformanceConfig(
        sample_rate=16000,
        preset="chamber_orchestra",
        bank_path=str(toy_bank),
        seed=101,
        max_workers=1,
    )
    cfg_w4 = replace(cfg_w1, max_workers=4)
    cfg_s2 = replace(cfg_w1, seed=202)

    r1 = render_score(score, cfg_w1)
    r4 = render_score(score, cfg_w4)
    r2 = render_score(score, cfg_s2)

    # Exact bit-for-bit reproducibility across worker counts!
    assert np.array_equal(r1.mix, r4.mix)
    assert r1.manifest.mix_sha256 == r4.manifest.mix_sha256
    for code in r1.chair_stems:
        assert np.array_equal(r1.chair_stems[code], r4.chair_stems[code])

    # Different seed changes waveforms while keeping note ledger & structure identical!
    assert not np.array_equal(r1.mix, r2.mix)
    assert r1.manifest.n_written_notes == r2.manifest.n_written_notes
    assert r1.manifest.n_rendered_player_notes == r2.manifest.n_rendered_player_notes


def test_unaffected_dry_players_never_change(toy_bank):
    score = _synthetic_ensemble_score()
    cfg = PerformanceConfig(
        sample_rate=16000,
        preset="orchestra",
        bank_path=str(toy_bank),
        max_workers=2,
    )
    base = render_score(score, cfg, return_player_stems=True)

    # 1. Cross-chair independence: edit Violin I's note pitch -> ONLY Violin I changes!
    edited_attacks = list(score.attacks)
    edited_attacks[1] = replace(edited_attacks[1], pitch=75)  # Violin I note 1
    edited_score = replace(score, attacks=tuple(edited_attacks))
    after_note = render_score(edited_score, cfg, return_player_stems=True)

    assert not np.array_equal(base.chair_stems["S08D01"], after_note.chair_stems["S08D01"])
    for code in ("S08D02", "S10D01", "S01D01", "S07D01", "S14D01"):
        assert np.array_equal(base.chair_stems[code], after_note.chair_stems[code])

    # 2. Within-section player independence: override ONE player (S08D01:p02) -> ONLY p02 changes!
    cfg_p02 = replace(
        cfg,
        player_overrides={"S08D01:p02": {"tilt_db_per_octave": 3.5, "vibrato_cents": 24.0}},
    )
    after_p02 = render_score(score, cfg_p02, return_player_stems=True)
    for pid, stem in base.player_stems.items():
        if pid == "S08D01:p02":
            assert not np.array_equal(stem, after_p02.player_stems[pid])
        else:
            assert np.array_equal(stem, after_p02.player_stems[pid]), (
                f"Unaffected player {pid} changed!"
            )

    # 3. Room / seating changes NEVER affect any dry stem!
    cfg_room = replace(
        cfg,
        room=RoomConfig(seating="american", wet=0.55, rt60_mid_s=2.4, room_seed=1234),
    )
    after_room = render_score(score, cfg_room, return_player_stems=True)
    assert not np.array_equal(base.mix, after_room.mix)
    for pid, stem in base.player_stems.items():
        assert np.array_equal(stem, after_room.player_stems[pid])


def test_library_provenance_pizzicato_and_honest_deterministic_fallback(toy_bank):
    score = _synthetic_ensemble_score()
    expected_sha = hashlib.sha256(toy_bank.read_bytes()).hexdigest()

    # Partial bank: Violin & Oboe use library; Cello, Timpani, Harp honestly report fallback!
    cfg = PerformanceConfig(
        sample_rate=16000,
        preset="chamber",
        bank_path=str(toy_bank),
        allow_fallback=True,
        desks={"S08D02": DeskSpec(articulation="pizzicato")},
        max_workers=1,
    )
    res = render_score(score, cfg)
    assert res.manifest.library_sha256 == expected_sha
    assert set(res.manifest.library_chairs) == {"S01D01", "S08D01", "S08D02"}
    assert set(res.manifest.fallback_chairs) == {"S07D01", "S10D01", "S14D01"}

    by_chair = {p.chair_code: p for p in res.manifest.players}
    assert by_chair["S08D02"].voice_name == "Violin/pizzicato"
    assert by_chair["S08D02"].backend == "library"
    assert by_chair["S07D01"].backend == "fallback"
    assert by_chair["S07D01"].fallback_reason is not None
    # Fallback stems produce audible, finite, well-behaved audio.
    for code in ("S07D01", "S10D01", "S14D01"):
        stem = res.chair_stems[code]
        assert np.isfinite(stem).all() and np.max(np.abs(stem)) > 1e-3

    # Disabling fallback raises clearly on missing families.
    with pytest.raises(ValueError, match="unavailable"):
        render_score(score, replace(cfg, allow_fallback=False))

    # Asset-free mode (bank_path=None): zero local file dependency, all chairs honestly fallback.
    fb_res = render_score(score, replace(cfg, bank_path=None))
    assert fb_res.manifest.library_sha256 is None
    assert fb_res.manifest.library_chairs == ()
    assert set(fb_res.manifest.fallback_chairs) == {c.code for c in score.chairs}


def test_block_invariance_cache_reuse_lru_budget_and_targeted_window(toy_bank, tmp_path):
    score = _synthetic_ensemble_score()
    cfg_small_blk = PerformanceConfig(
        sample_rate=16000,
        preset="chamber_orchestra",
        bank_path=str(toy_bank),
        block_seconds=1.25,
        max_workers=2,
    )
    cfg_big_blk = replace(cfg_small_blk, block_seconds=12.0)

    r_small = render_score(score, cfg_small_blk)
    r_big = render_score(score, cfg_big_blk)
    # Dry stems are BIT-FOR-BIT identical across block sizes; wet mix matches to float32 precision!
    for code in r_small.chair_stems:
        assert np.array_equal(r_small.chair_stems[code], r_big.chair_stems[code])
    np.testing.assert_allclose(r_small.mix, r_big.mix, atol=2e-5)

    # Streaming-to-disk WAV matches in-memory mix bit-for-bit!
    stream_dir = tmp_path / "stream"
    r_stream = render_score(
        score,
        cfg_small_blk,
        output_dir=stream_dir,
        write_wav=True,
        return_audio=False,
        return_chair_stems=False,
    )
    assert r_stream.mix is None
    wav_data, wav_sr = sf.read(stream_dir / "mix.wav", dtype="float32")
    assert wav_sr == 16000
    assert np.array_equal(wav_data, r_small.mix)

    # Content-addressed disk cache tests.
    cache_dir = tmp_path / "cache"
    cfg_cached = replace(cfg_small_blk, cache_dir=str(cache_dir), block_seconds=2.0)
    renderer = OrchestraRenderer(cfg_cached)

    # 1. Cold render -> 0 hits, all misses.
    cold = renderer.render(score, return_chair_stems=True)
    assert cold.manifest.stats.cache_hits == 0
    assert cold.manifest.stats.cache_misses == cold.manifest.stats.player_block_tasks

    # 2. Warm identical render -> 100% cache hits & bit-exact output!
    warm = renderer.render(score)
    assert warm.manifest.stats.cache_misses == 0
    assert warm.manifest.stats.cache_hits == warm.manifest.stats.player_block_tasks
    assert np.array_equal(cold.mix, warm.mix)

    # 3. Room/seating-only change -> 100% dry cache hits!
    room_changed = renderer.render(
        score,
        config_override=replace(cfg_cached, room=RoomConfig(seating="american", wet=0.45)),
    )
    assert room_changed.manifest.stats.cache_misses == 0
    assert room_changed.manifest.stats.cache_hits == room_changed.manifest.stats.player_block_tasks

    # 4. Localized single-note edit in Violin I bar 2 -> most blocks & ALL other chairs hit cache!
    edited_attacks = list(score.attacks)
    edited_attacks[3] = replace(
        edited_attacks[3], pitch=78
    )  # Violin I, final half note (3.1..4.1s)
    edited_score = replace(score, attacks=tuple(edited_attacks))
    inc = renderer.render(edited_score)
    assert inc.manifest.stats.cache_hits > inc.manifest.stats.cache_misses
    assert inc.manifest.stats.cache_misses > 0

    # 5. Single-player override (S08D01:p01) -> ONLY p01's blocks miss cache!
    p01_cfg = replace(cfg_cached, player_overrides={"S08D01:p01": {"tilt_db_per_octave": 2.5}})
    p01_res = renderer.render(score, config_override=p01_cfg)
    assert p01_res.manifest.stats.cache_misses == p01_res.manifest.stats.total_blocks

    # 6. Targeted window re-render matches full render bit-for-bit on dry stems & tightly on wet mix!
    win_start, win_end = 1.5, 3.5
    win = renderer.render_window(score, win_start, win_end, return_chair_stems=True)
    i0, i1 = round(win_start * 16000), round(win_end * 16000)
    for code in cold.chair_stems:
        assert np.array_equal(win.chair_stems[code], cold.chair_stems[code][i0:i1])
    np.testing.assert_allclose(win.mix, cold.mix[i0:i1], atol=1e-3)

    # 7. Strict cache disk budget enforcement (LRU eviction) + compact silent-block encoding.
    tiny_cache = tmp_path / "tiny_cache"
    cfg_budget = replace(cfg_small_blk, cache_dir=str(tiny_cache), cache_max_bytes=1_000_000)
    b_res = render_score(score, cfg_budget)
    assert b_res.manifest.stats.cache_bytes <= 1_000_000
    # Verify silent blocks take only the sparse header and integrity tag and decode bit-for-bit to zeros.
    from symphony.performance import BlockCache

    bc = BlockCache(tmp_path / "sparse_check")
    zeros = np.zeros(8000, dtype=np.float32)
    bc.put("aa" + "0" * 62, zeros)
    assert bc.total_bytes() == 32
    assert np.array_equal(bc.get("aa" + "0" * 62, 8000), zeros)


def test_original_audition_fixture_and_cli_asset_free(tmp_path):
    score = make_audition_score(include_unselected_decoys=True)
    assert len(score.bars) == 24
    assert len(score.chairs) == 14
    assert len(score.attacks) > len(score.notes)  # Includes unselected decoy attacks

    # Save score JSON and invoke CLI window subcommand completely asset-free (--fallback-only).
    score_path = tmp_path / "audition.json"
    score.save(score_path)
    out_dir = tmp_path / "cli_out"
    cli_main(
        [
            "window",
            str(score_path),
            "--start",
            "6.0",
            "--end",
            "8.0",
            "--fallback-only",
            "--preset",
            "chamber",
            "--sample-rate",
            "16000",
            "--workers",
            "2",
            "--out",
            str(out_dir),
        ]
    )
    assert (out_dir / "mix.wav").is_file()
    assert (out_dir / "manifest.json").is_file()
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["version"] == PERFORMANCE_VERSION
    assert manifest["total_duration_s"] == pytest.approx(2.0, abs=0.01)
    assert manifest["library_sha256"] is None
    data, sr = sf.read(out_dir / "mix.wav", dtype="float32")
    assert sr == 16000 and data.shape == (32000, 2) and np.max(np.abs(data)) > 1e-3


def test_cache_eviction_preserves_unrelated_audio_and_rejects_bad_payload(tmp_path):
    from symphony.performance import BlockCache

    cache = BlockCache(tmp_path, max_bytes=1000)
    key = "a" * 64
    cache.put(key, np.ones(10, np.float32))
    data = tmp_path / "aa" / (key + ".f32")
    sibling = data.with_name("take.f32")
    sibling.write_bytes(b"audio")
    data.write_bytes(data.read_bytes()[:-1] + bytes([data.read_bytes()[-1] ^ 255]))
    assert cache.get(key, 10) is None
    with pytest.raises(ValueError):
        cache.put("../not-a-key", np.zeros(1))
    cache.clear()
    assert sibling.read_bytes() == b"audio" and not data.exists()


def test_no_silently_ignored_stream_normalization():
    renderer = OrchestraRenderer(PerformanceConfig(max_workers=1))
    with pytest.raises(ValueError, match="buffered"):
        renderer.render(make_audition_score(), return_audio=False, normalize_peak=0.85)


def _two_notes(start=0.1, high=73):
    chair = Chair(8, 1)
    return Score(
        (Bar(0, 96, 4, 4), Bar(96, 192, 4, 4)),
        ((0, start), (96, start + 1), (192, start + 2)),
        (
            Attack(start, start + 0.9, 69, chair, 80, 0.9, 0.8),
            Attack(start + 1, start + 1.9, high, chair, 80, 0.9, 0.8),
        ),
        (Written(0, 0, 96), Written(1, 96, 192)),
    )


def _small_config(**kwargs):
    return PerformanceConfig(
        preset="chamber",
        sample_rate=16000,
        max_workers=1,
        toggles=RenderToggles(humanize_timing=False, phrase_timing=False, room=False),
        **kwargs,
    )


@pytest.mark.parametrize("measured", (False, True))
def test_exact_cache_identity_and_fixed_motion(measured, toy_bank, tmp_path):
    cfg = _small_config(bank_path=toy_bank if measured else None)
    renderer = OrchestraRenderer(replace(cfg, cache_dir=str(tmp_path / "blocks")))
    plain, moved = _two_notes(), _two_notes(0.1000004)
    one = renderer.render(plain)
    two = renderer.render(moved)
    assert two.manifest.stats.cache_misses == 1
    assert np.array_equal(two.mix, render_mix(moved, cfg).mix)
    assert np.allclose(one.mix, two.mix, atol=1e-6)
    assert one.chair_stems is None
    plain.save(tmp_path / "ledger.json")
    assert (
        hashlib.sha256((tmp_path / "ledger.json").read_bytes()).hexdigest()
        == one.manifest.score_sha256
    )


def test_event_receipts_survive_cache_and_limit_to_window(toy_bank, tmp_path):
    with np.load(toy_bank, allow_pickle=False) as archive:
        data = dict(archive)
    data["shape"][0, 104:] = 0
    np.savez(toy_bank, **data)
    score = _two_notes(high=108)
    cfg = _small_config(bank_path=toy_bank, cache_dir=str(tmp_path / "cache"))
    renderer = OrchestraRenderer(cfg)
    cold = renderer.render(score)
    warm = OrchestraRenderer(cfg).render(score)
    assert warm.manifest.stats.cache_misses == 0
    assert cold.manifest.players == warm.manifest.players
    assert warm.manifest.fallback_chairs == warm.manifest.library_chairs == ("S08D01",)
    (receipt,) = warm.manifest.players
    assert (receipt.backend, receipt.library_events, receipt.fallback_events) == ("mixed", 1, 1)
    window = renderer.render_window(score, 0.2, 0.5)
    assert window.manifest.stats.cache_misses == 0
    assert window.manifest.players[0].backend == "library"
    assert window.manifest.n_written_notes == window.manifest.n_rendered_player_notes == 1
    with pytest.raises(ValueError, match="spectral support"):
        renderer.render(score, config_override=replace(cfg, allow_fallback=False))


def test_long_bank_tails_and_normalized_file_hash(toy_bank, tmp_path):
    with np.load(toy_bank, allow_pickle=False) as archive:
        data = dict(archive)
    data["controls"][..., 1] = 3
    np.savez(toy_bank, **data)
    score = _two_notes()
    short = _small_config(bank_path=toy_bank, block_seconds=1)
    destination = tmp_path / "render"
    a = render_mix(score, short, output_dir=destination, write_wav=True, normalize_peak=0.8)
    b = render_mix(score, replace(short, block_seconds=12), normalize_peak=0.8)
    samples, sr = sf.read(destination / "mix.wav", dtype="float32")
    assert sr == short.sample_rate and np.array_equal(samples, a.mix)
    assert hashlib.sha256(samples.tobytes()).hexdigest() == a.manifest.mix_sha256
    assert np.array_equal(a.mix, b.mix)
    with pytest.raises(FileExistsError):
        render_mix(score, short, output_dir=destination, write_wav=True)


def test_control_suites_reject_ignored_flags_and_previous_runs(tmp_path):
    for command in ("audition", "benchmark"):
        with pytest.raises(SystemExit):
            cli_main([command, "--mode", "performance", "--out", str(tmp_path)])
        (tmp_path / "marker").write_text("leave intact")
        with pytest.raises(FileExistsError):
            cli_main([command, "--out", str(tmp_path)])
