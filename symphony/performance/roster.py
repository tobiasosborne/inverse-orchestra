"""Deterministic orchestral roster, section sizing, seating layout and player individuality."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np

from symphony.score import Chair, Score

from .config import DeskSpec, PerformanceConfig, PlayerSpec, canonical_json

STRING_NAMES = frozenset({"Violin", "Viola", "Cello", "Double bass"})
WIND_NAMES = frozenset({"Flute", "Piccolo", "Oboe", "Clarinet", "Bassoon"})
BRASS_NAMES = frozenset({"Horn", "Trumpet", "Trombone", "Tuba"})
VOICE_NAMES = frozenset({"Voice", "Low voices"})
PLUCKED_NAMES = frozenset({"Harp", "Harp bass"})
PERCUSSION_NAMES = frozenset({"Timpani", "Percussion"})
ORGAN_NAMES = frozenset({"Organ", "Organ bass"})

# Default section sizes by ensemble preset.
_PRESET_SIZES: dict[str, dict[str, int]] = {
    "orchestra": {
        "Violin": 6,
        "Viola": 4,
        "Cello": 4,
        "Double bass": 3,
        "Voice": 4,
        "Low voices": 4,
    },
    "chamber_orchestra": {
        "Violin": 4,
        "Viola": 3,
        "Cello": 2,
        "Double bass": 2,
        "Voice": 2,
        "Low voices": 2,
    },
    "chamber": {},
    "solo": {},
}

# Family-level acoustic calibration (tuned for real Iowa bank + orchestral balance).
# (tilt_db_oct, vibrato_hz, vibrato_cents, vibrato_delay_s, attack_scale, release_scale,
#  noise_scale, motion_scale, onset_jitter_s, intonation_drift_cents, portamento, base_gain_db)
_FAMILY_DEFAULTS: dict[str, tuple[float, ...]] = {
    "Violin": (-0.65, 5.55, 13.5, 0.11, 0.42, 0.78, 0.72, 0.85, 0.0095, 1.8, 0.42, 0.8),
    "Viola": (-0.85, 5.10, 12.0, 0.12, 0.46, 0.82, 0.75, 0.82, 0.0105, 1.8, 0.36, 1.0),
    "Cello": (-0.55, 4.75, 13.0, 0.13, 0.48, 0.85, 0.70, 0.85, 0.0110, 1.7, 0.40, 1.4),
    "Double bass": (-0.90, 4.15, 7.5, 0.16, 0.56, 0.90, 0.65, 0.72, 0.0135, 2.0, 0.18, -0.5),
    "Flute": (-0.25, 5.05, 9.5, 0.12, 0.50, 0.72, 0.85, 0.80, 0.0065, 1.4, 0.10, -2.2),
    "Piccolo": (-0.40, 5.40, 8.0, 0.10, 0.45, 0.65, 0.75, 0.75, 0.0060, 1.5, 0.05, -3.5),
    "Oboe": (-0.30, 4.85, 7.8, 0.13, 0.58, 0.75, 0.82, 0.80, 0.0060, 1.3, 0.08, -0.2),
    "Clarinet": (-0.35, 4.60, 2.2, 0.16, 0.60, 0.78, 0.78, 0.72, 0.0065, 1.2, 0.08, -0.4),
    "Bassoon": (-0.45, 4.45, 5.0, 0.15, 0.58, 0.76, 0.78, 0.75, 0.0075, 1.4, 0.08, 0.2),
    "Horn": (-0.60, 4.50, 1.6, 0.20, 0.76, 0.88, 0.72, 0.68, 0.0085, 1.4, 0.06, -1.6),
    "Trumpet": (-0.50, 5.10, 1.8, 0.18, 0.52, 0.76, 0.70, 0.68, 0.0065, 1.2, 0.04, -1.6),
    "Trombone": (-0.60, 4.40, 1.4, 0.20, 0.58, 0.82, 0.70, 0.68, 0.0085, 1.4, 0.14, -1.8),
    "Tuba": (-0.75, 4.00, 1.0, 0.22, 0.72, 0.88, 0.65, 0.62, 0.0105, 1.6, 0.05, -2.4),
    "Timpani": (0.0, 0.0, 0.0, 0.0, 0.85, 1.05, 0.80, 0.40, 0.0055, 0.8, 0.0, 0.6),
    "Percussion": (0.0, 0.0, 0.0, 0.0, 0.80, 0.90, 1.00, 0.40, 0.0050, 0.0, 0.0, -2.0),
    "Harp": (-0.25, 0.0, 0.0, 0.0, 0.75, 1.15, 0.50, 0.45, 0.0060, 0.8, 0.0, 1.6),
    "Harp bass": (-0.30, 0.0, 0.0, 0.0, 0.80, 1.20, 0.50, 0.45, 0.0065, 0.8, 0.0, 1.2),
    "Voice": (-0.40, 5.40, 15.0, 0.12, 0.65, 0.90, 0.80, 0.85, 0.0100, 2.2, 0.35, 0.5),
    "Low voices": (-0.55, 5.00, 12.5, 0.14, 0.70, 0.92, 0.80, 0.82, 0.0110, 2.2, 0.30, 0.5),
    "Organ": (0.0, 0.0, 0.0, 0.0, 0.65, 0.85, 0.55, 0.15, 0.0020, 0.3, 0.0, -2.5),
    "Organ bass": (0.0, 0.0, 0.0, 0.0, 0.75, 0.90, 0.55, 0.15, 0.0025, 0.3, 0.0, -2.0),
}


def _player_seed(chair_code: str, member_index: int, global_seed: int, salt: str) -> int:
    tag = canonical_json([chair_code, member_index, global_seed, salt])
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _stage_anchor(chair: Chair, seating: str) -> tuple[float, float, float, float]:
    """Return (anchor_x, anchor_y, spread_x, spread_y) for an orchestral chair."""
    name = chair.part.name
    desk = chair.desk

    if name == "Violin":
        if seating == "european":
            if desk == 1:
                return (-0.64, 0.18, 0.24, 0.22)
            if desk == 2:
                return (0.64, 0.18, 0.24, 0.22)
            # Additional violin desks (e.g. solo concertmaster or divisi III)
            side = -1.0 if desk % 2 == 1 else 1.0
            return (side * 0.42, 0.22 + 0.06 * min(desk - 3, 3), 0.18, 0.16)
        # American layout: Violin I outer-left, Violin II inner-left
        if desk == 1:
            return (-0.72, 0.18, 0.20, 0.24)
        if desk == 2:
            return (-0.34, 0.28, 0.20, 0.22)
        return (-0.52, 0.34 + 0.05 * min(desk - 3, 3), 0.18, 0.18)

    if name == "Viola":
        if seating == "european":
            return (0.14 + 0.08 * (desk - 1), 0.28, 0.20, 0.20)
        return (0.20 + 0.08 * (desk - 1), 0.28, 0.20, 0.20)

    if name == "Cello":
        if seating == "european":
            return (0.34 + 0.06 * (desk - 1), 0.24, 0.22, 0.22)
        return (0.62 - 0.06 * (desk - 1), 0.22, 0.22, 0.22)

    if name == "Double bass":
        if seating == "european":
            return (-0.64 + 0.06 * (desk - 1), 0.56, 0.18, 0.22)
        return (0.74 - 0.06 * (desk - 1), 0.56, 0.18, 0.22)

    # Woodwinds: raised center-mid (Flute/Oboe front wind row; Clarinet/Bassoon behind)
    if name == "Flute":
        return (-0.22 + 0.11 * (desk - 1), 0.52, 0.06, 0.04)
    if name == "Piccolo":
        return (-0.34 + 0.08 * (desk - 1), 0.52, 0.04, 0.04)
    if name == "Oboe":
        return (0.06 + 0.11 * (desk - 1), 0.52, 0.06, 0.04)
    if name == "Clarinet":
        return (-0.22 + 0.11 * (desk - 1), 0.64, 0.06, 0.04)
    if name == "Bassoon":
        return (0.08 + 0.11 * (desk - 1), 0.64, 0.06, 0.04)

    # Brass: rear arc (Horns mid-left; Trumpets/Trombones/Tuba center-right to right)
    if name == "Horn":
        return (-0.52 + 0.10 * (desk - 1), 0.72, 0.06, 0.05)
    if name == "Trumpet":
        return (0.14 + 0.10 * (desk - 1), 0.80, 0.05, 0.04)
    if name == "Trombone":
        return (0.42 + 0.10 * (desk - 1), 0.82, 0.06, 0.05)
    if name == "Tuba":
        return (0.68, 0.84, 0.04, 0.04)

    # Percussion, Harp, Voices, Organ
    if name == "Timpani":
        return (-0.12, 0.88, 0.08, 0.04)
    if name == "Percussion":
        return (0.18 + 0.12 * (desk - 1), 0.90, 0.10, 0.04)
    if name in ("Harp", "Harp bass"):
        return (-0.78 if seating == "american" else -0.58, 0.44, 0.06, 0.05)
    if name in ("Voice", "Low voices"):
        offset = -0.10 if name == "Voice" else 0.10
        return (offset + 0.06 * (desk - 1), 0.14 if desk == 1 else 0.78, 0.22, 0.08)
    if name in ("Organ", "Organ bass"):
        return (0.0, 0.94, 0.25, 0.03)
    return (0.0, 0.50, 0.10, 0.10)


def _body_formant_profile(family: str, rng: np.random.Generator, scale: float) -> tuple[float, ...]:
    """Generate a smooth, instrument-specific wooden/acoustic body coloration curve."""
    if scale <= 0.0:
        return ()
    n_harm = 16
    k = np.arange(1, n_harm + 1, dtype=np.float64)
    # Two gentle resonances per player give every instrument an authentic individual voice.
    if family in STRING_NAMES:
        c1 = rng.uniform(1.6, 3.2)
        c2 = rng.uniform(5.2, 9.5)
        w1 = rng.uniform(0.9, 1.7)
        w2 = rng.uniform(1.8, 3.4)
        a1 = rng.normal(0.0, 1.35)
        a2 = rng.normal(0.0, 1.15)
        curve = a1 * np.exp(-0.5 * ((k - c1) / w1) ** 2) + a2 * np.exp(-0.5 * ((k - c2) / w2) ** 2)
        curve -= curve.mean() * 0.45
    elif family in WIND_NAMES or family in BRASS_NAMES:
        c1 = rng.uniform(2.0, 5.0)
        w1 = rng.uniform(1.2, 2.5)
        a1 = rng.normal(0.0, 0.85)
        curve = a1 * np.exp(-0.5 * ((k - c1) / w1) ** 2)
    else:
        return ()
    curve = np.clip(curve * scale, -4.5, 4.5)
    return tuple(round(float(v), 3) for v in curve)


def section_size_for_chair(chair: Chair, config: PerformanceConfig) -> int:
    """Resolve section player count for a chair from preset and explicit desk overrides."""
    desk_spec = config.desks.get(chair.code)
    if desk_spec is not None and desk_spec.section_size is not None:
        return desk_spec.section_size
    return _PRESET_SIZES.get(config.preset, {}).get(chair.part.name, 1)


def build_chair_players(chair: Chair, config: PerformanceConfig) -> tuple[PlayerSpec, ...]:
    """Build deterministic PlayerSpec objects for one chair, independent of other chairs."""
    family = chair.part.name
    desk_spec = config.desks.get(chair.code, DeskSpec())
    n_players = section_size_for_chair(chair, config)
    toggles = config.toggles

    (
        base_tilt,
        base_vib_hz,
        base_vib_cents,
        base_vib_delay,
        base_attack,
        base_release,
        base_noise,
        base_motion,
        base_jitter,
        base_drift,
        base_porta,
        base_gain_db,
    ) = _FAMILY_DEFAULTS.get(
        family, (-0.4, 4.8, 4.0, 0.12, 0.65, 0.85, 0.75, 0.70, 0.008, 1.2, 0.1, 0.0)
    )

    # Energy-preserving section scaling with warm orchestral body (+0.9 dB for 6 players vs solo).
    section_gain_db = -8.8 * np.log10(n_players) if n_players > 1 else 0.0
    anchor_x, anchor_y, spread_x, spread_y = _stage_anchor(chair, config.room.seating)

    players: list[PlayerSpec] = []
    for idx in range(n_players):
        player_id = f"{chair.code}:p{idx:02d}"
        p_seed = _player_seed(chair.code, idx, config.seed, "player")
        rng = np.random.default_rng(_player_seed(chair.code, idx, config.seed, "profile"))

        # Seating progression: front desk principal at rank=0, back stands further out/back.
        stand = idx // 2
        n_stands = max(1, (n_players + 1) // 2)
        depth_frac = stand / max(1, n_stands - 1) if n_stands > 1 else 0.0
        inside_sign = -1.0 if (idx % 2 == 0) else 1.0
        jitter_x = float(rng.uniform(-0.025, 0.025))
        jitter_y = float(rng.uniform(-0.02, 0.02))
        if n_players == 1:
            stage_x = anchor_x + desk_spec.stage_x_offset
            stage_y = anchor_y + desk_spec.stage_y_offset
        else:
            side_dir = -1.0 if anchor_x < 0 else (1.0 if anchor_x > 0 else inside_sign)
            stage_x = (
                anchor_x
                + side_dir * (depth_frac - 0.35) * spread_x * 0.75
                + inside_sign * spread_x * 0.24
                + jitter_x
                + desk_spec.stage_x_offset
            )
            stage_y = anchor_y + depth_frac * spread_y + jitter_y + desk_spec.stage_y_offset
        stage_x = float(np.clip(stage_x, -0.96, 0.96))
        stage_y = float(np.clip(stage_y, 0.05, 0.96))

        if n_players == 1:
            role = "soloist"
        elif idx == 0:
            role = "principal"
        else:
            role = "section"

        # Back-desk players sit slightly warmer and gentler than the front principal.
        timbre_active = toggles.humanize_timbre
        depth_tilt = -0.75 * depth_frac if (n_players > 1 and family in STRING_NAMES) else 0.0
        tilt = base_tilt + depth_tilt
        attack_scale = base_attack * (1.0 + 0.14 * depth_frac)
        release_scale = base_release * (1.0 + 0.08 * depth_frac)
        noise_scale = base_noise * (1.0 - 0.22 * depth_frac if family in STRING_NAMES else 1.0)
        motion_scale = base_motion
        member_gain_db = base_gain_db + section_gain_db + desk_spec.gain_db
        if n_players > 1 and idx == 0:
            member_gain_db += 0.65  # Principal projects subtly clearer leadership.
        elif n_players > 1:
            member_gain_db -= 0.15 * depth_frac

        if timbre_active:
            tilt += float(rng.normal(0.0, 0.55 if family in STRING_NAMES else 0.35))
            attack_scale *= float(np.exp(rng.normal(0.0, 0.12)))
            release_scale *= float(np.exp(rng.normal(0.0, 0.10)))
            noise_scale *= float(np.exp(rng.normal(0.0, 0.14)))
            motion_scale *= float(np.exp(rng.normal(0.0, 0.10)))
            member_gain_db += float(rng.normal(0.0, 0.55))
            harmonic_db = _body_formant_profile(family, rng, 1.0)
        else:
            harmonic_db = ()

        # Subtle static tuning bias & dynamic landing drift.
        tuning_amp = toggles.tuning_scale if toggles.humanize_tuning else 0.0
        if tuning_amp > 0.0:
            bias_sigma = 1.0 if role in ("principal", "soloist") else 2.6
            if family in STRING_NAMES and n_players > 1:
                # Deterministic stratified spread prevents accidental clustering in small sections.
                strata = ((idx + 0.5) / n_players - 0.5) * 4.2
                detune_cents = float(
                    np.clip(
                        (0.55 * strata + rng.normal(0.0, bias_sigma * 0.65)) * tuning_amp, -14, 14
                    )
                )
            else:
                detune_cents = float(np.clip(rng.normal(0.0, bias_sigma) * tuning_amp, -10, 10))
            intonation_drift = float(np.clip(base_drift * tuning_amp, 0.0, 12.0))
        else:
            detune_cents = 0.0
            intonation_drift = 0.0

        # Distinct per-player expressive vibrato (crucial for singing orchestral strings).
        vib_amp = toggles.vibrato_scale if toggles.humanize_vibrato else 0.0
        if base_vib_cents > 0.0 and vib_amp > 0.0:
            if n_players > 1:
                rate_strata = ((idx + 0.5) / n_players - 0.5) * 0.72
                vibrato_hz: float | None = float(
                    np.clip(base_vib_hz + rate_strata + rng.normal(0.0, 0.16), 3.2, 7.2)
                )
            else:
                vibrato_hz = float(np.clip(base_vib_hz + rng.normal(0.0, 0.22), 3.2, 7.2))
            depth_mult = float(np.exp(rng.normal(0.0, 0.16))) * (1.08 if idx == 0 else 1.0)
            vibrato_cents: float | None = float(
                np.clip(base_vib_cents * depth_mult * vib_amp, 0.0, 40.0)
            )
            vibrato_delay = float(np.clip(base_vib_delay + rng.uniform(-0.04, 0.065), 0.02, 0.35))
        elif base_vib_cents > 0.0:
            vibrato_hz = base_vib_hz
            vibrato_cents = 0.0
            vibrato_delay = base_vib_delay
        else:
            vibrato_hz = 0.0
            vibrato_cents = 0.0
            vibrato_delay = 0.0

        # Subtle onset dispersion (principal anchors the cue; section players breathe organically).
        timing_amp = toggles.timing_scale if toggles.humanize_timing else 0.0
        if timing_amp > 0.0:
            bias_sd = 0.0018 if role in ("principal", "soloist") else 0.0042
            onset_bias = float(np.clip(rng.normal(0.0, bias_sd) * timing_amp, -0.018, 0.018))
            jitter_mult = 0.65 if role == "principal" else (0.75 if role == "soloist" else 1.0)
            onset_jitter = float(
                np.clip(base_jitter * jitter_mult * rng.uniform(0.82, 1.18) * timing_amp, 0.0, 0.03)
            )
            portamento = float(np.clip(base_porta * rng.uniform(0.7, 1.3), 0.0, 0.95))
        else:
            onset_bias = 0.0
            onset_jitter = 0.0
            portamento = base_porta

        spec = PlayerSpec(
            player_id=player_id,
            chair_code=chair.code,
            section=chair.section,
            desk=chair.desk,
            member_index=idx,
            section_size=n_players,
            family=family,
            role=role,
            seed=p_seed,
            tilt_db_per_octave=round(float(np.clip(tilt, -7.5, 7.5)), 4),
            detune_cents=round(detune_cents, 4),
            vibrato_hz=None if vibrato_hz is None else round(vibrato_hz, 4),
            vibrato_cents=None if vibrato_cents is None else round(vibrato_cents, 4),
            vibrato_delay_s=round(vibrato_delay, 4),
            attack_scale=round(float(np.clip(attack_scale, 0.25, 3.5)), 4),
            release_scale=round(float(np.clip(release_scale, 0.25, 3.5)), 4),
            noise_scale=round(float(np.clip(noise_scale, 0.0, 2.5)), 4),
            motion_scale=round(float(np.clip(motion_scale if timbre_active else 0.0, 0.0, 1.8)), 4),
            harmonic_db=harmonic_db,
            onset_bias_s=round(onset_bias, 6),
            onset_jitter_s=round(onset_jitter, 6),
            intonation_drift_cents=round(intonation_drift, 4),
            portamento_propensity=round(portamento, 4),
            gain_db=round(float(np.clip(member_gain_db, -28.0, 12.0)), 4),
            stage_x=round(stage_x, 4),
            stage_y=round(stage_y, 4),
        )

        # Apply explicit per-player overrides last (never affects any sibling player!).
        override = config.player_overrides.get(player_id)
        if override:
            clean = dict(override)
            if "harmonic_db" in clean:
                clean["harmonic_db"] = tuple(clean["harmonic_db"])
            spec = replace(spec, **clean)
        players.append(spec)
    return tuple(players)


def build_roster(score: Score, config: PerformanceConfig) -> dict[str, tuple[PlayerSpec, ...]]:
    """Build deterministic player specs for all active chairs in a score."""
    return {chair.code: build_chair_players(chair, config) for chair in score.chairs}
