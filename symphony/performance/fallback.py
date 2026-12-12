"""Acoustic backend wrapper for experiments.library.play.Library plus honest fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.library.features import LIMIT, NOISE_EDGES, STRINGS, H, hz, norm
from experiments.library.play import Envelope, Library, Note, Player, random_stream

# Family-specific fallback acoustic parameters.
# (rolloff_power, odd_boost, rise_s, release_s, sweep_cents, vibrato_hz, vibrato_cents,
#  flutter_db, level_db, decay_db_s, noise_level, formants_hz_bw_db)
_FALLBACK_SPECS: dict[str, tuple] = {
    "Violin": (
        1.25,
        1.0,
        0.075,
        0.13,
        -6.0,
        5.5,
        11.0,
        0.55,
        0.5,
        0.0,
        0.022,
        ((285, 65, 4.5), (520, 110, 5.0), (2450, 650, 4.0)),
    ),
    "Viola": (
        1.32,
        1.0,
        0.085,
        0.15,
        -4.5,
        5.1,
        10.0,
        0.50,
        0.2,
        0.0,
        0.022,
        ((225, 55, 5.0), (410, 95, 5.0), (1950, 550, 3.0)),
    ),
    "Cello": (
        1.35,
        1.0,
        0.095,
        0.17,
        -5.5,
        4.7,
        11.0,
        0.50,
        0.6,
        0.0,
        0.018,
        ((105, 30, 5.5), (210, 55, 5.5), (1150, 380, 3.2)),
    ),
    "Double bass": (
        1.45,
        1.0,
        0.115,
        0.20,
        -8.0,
        4.1,
        6.0,
        0.45,
        1.0,
        0.0,
        0.015,
        ((72, 22, 5.0), (150, 45, 5.0), (620, 220, 2.5)),
    ),
    "Flute": (
        2.15,
        1.0,
        0.065,
        0.12,
        -4.0,
        5.0,
        9.0,
        0.55,
        -1.2,
        0.0,
        0.032,
        ((650, 350, 2.5), (1650, 600, 1.5)),
    ),
    "Piccolo": (
        2.25,
        1.0,
        0.045,
        0.09,
        -3.5,
        5.4,
        7.5,
        0.45,
        -2.0,
        0.0,
        0.026,
        ((1500, 650, 3.0), (3200, 1000, 2.0)),
    ),
    "Oboe": (
        1.10,
        1.0,
        0.055,
        0.10,
        -2.0,
        4.8,
        7.5,
        0.50,
        -0.4,
        0.0,
        0.018,
        ((1150, 340, 8.5), (2750, 650, 5.0)),
    ),
    "Clarinet": (
        1.40,
        2.4,
        0.055,
        0.10,
        1.5,
        4.6,
        2.0,
        0.42,
        -0.8,
        0.0,
        0.016,
        ((420, 180, 3.5), (1550, 520, 4.5)),
    ),
    "Bassoon": (
        1.28,
        1.0,
        0.065,
        0.13,
        2.5,
        4.4,
        4.5,
        0.45,
        -0.2,
        0.0,
        0.016,
        ((460, 140, 7.5), (1120, 320, 5.0)),
    ),
    "Horn": (
        1.55,
        1.0,
        0.070,
        0.13,
        -4.0,
        4.5,
        1.4,
        0.38,
        0.4,
        0.0,
        0.012,
        ((340, 140, 6.0), (740, 260, 4.5)),
    ),
    "Trumpet": (
        1.15,
        1.0,
        0.040,
        0.10,
        -5.0,
        5.0,
        1.5,
        0.35,
        0.2,
        0.0,
        0.015,
        ((1180, 420, 6.0), (2450, 700, 4.5)),
    ),
    "Trombone": (
        1.25,
        1.0,
        0.055,
        0.13,
        -3.0,
        4.4,
        1.2,
        0.35,
        0.5,
        0.0,
        0.013,
        ((520, 210, 6.5), (1250, 420, 4.0)),
    ),
    "Tuba": (
        1.50,
        1.0,
        0.080,
        0.17,
        -3.5,
        4.0,
        1.0,
        0.32,
        1.2,
        0.0,
        0.012,
        ((210, 90, 6.5), (480, 180, 4.0)),
    ),
    "Timpani": (
        1.95,
        1.0,
        0.006,
        0.65,
        34.0,
        0.0,
        0.0,
        0.20,
        2.5,
        11.5,
        0.095,
        ((110, 55, 6.5), (240, 110, 3.0)),
    ),
    "Percussion": (
        1.40,
        1.0,
        0.004,
        0.24,
        12.0,
        0.0,
        0.0,
        0.20,
        0.0,
        24.0,
        0.35,
        ((600, 400, 3.0), (2800, 1200, 4.0)),
    ),
    "Harp": (
        1.42,
        1.0,
        0.005,
        0.82,
        4.0,
        0.0,
        0.0,
        0.15,
        0.2,
        8.5,
        0.012,
        ((320, 140, 4.0), (880, 360, 2.5)),
    ),
    "Harp bass": (
        1.48,
        1.0,
        0.006,
        0.95,
        4.5,
        0.0,
        0.0,
        0.15,
        0.8,
        7.5,
        0.012,
        ((160, 80, 4.5), (450, 190, 3.0)),
    ),
    "Voice": (
        1.45,
        1.0,
        0.085,
        0.16,
        -7.0,
        5.4,
        14.0,
        0.55,
        0.2,
        0.0,
        0.025,
        ((540, 110, 7.5), (1120, 180, 6.0), (2650, 320, 4.5)),
    ),
    "Low voices": (
        1.52,
        1.0,
        0.095,
        0.18,
        -6.0,
        5.0,
        12.0,
        0.50,
        0.5,
        0.0,
        0.022,
        ((420, 95, 7.5), (920, 160, 5.5), (2350, 300, 4.0)),
    ),
    "Organ": (
        1.25,
        1.0,
        0.028,
        0.12,
        0.0,
        0.0,
        0.0,
        0.05,
        -1.5,
        0.0,
        0.014,
        ((480, 240, 3.5), (1900, 700, 2.5)),
    ),
    "Organ bass": (
        1.35,
        1.0,
        0.042,
        0.16,
        0.0,
        0.0,
        0.0,
        0.05,
        -0.8,
        0.0,
        0.012,
        ((150, 80, 4.5), (600, 260, 2.5)),
    ),
}

_PLUCKED_FAMILIES = frozenset({"Harp", "Harp bass", "Timpani", "Percussion"})


@dataclass(frozen=True)
class VoiceResolution:
    """Explicit provenance of how a family/articulation will be synthesized."""

    backend: str  # "library" | "fallback"
    voice_name: str
    reason: str | None = None


class FallbackEngine:
    """Honest, deterministic physical-formant fallback synthesizer emitting Library Envelopes."""

    def __init__(self, *, sample_rate: int = 24000, a4_hz: float = 440.0) -> None:
        self.sample_rate = sample_rate
        self.a4_hz = a4_hz

    def _partials(self, f0_max: float) -> np.ndarray:
        h = H[(H * f0_max < 0.46 * self.sample_rate) & (H * f0_max < LIMIT)]
        if len(h) == 0:
            # Always keep at least fundamental if Nyquist allows.
            if f0_max < 0.48 * self.sample_rate:
                return np.array([1], dtype=int)
            raise ValueError("Fundamental exceeds Nyquist frequency")
        return h

    def _harmonic_shape(
        self,
        family: str,
        f0: float,
        velocity: float,
        player: Player,
        h: np.ndarray,
        *,
        attack_phase: bool,
    ) -> np.ndarray:
        spec = _FALLBACK_SPECS.get(family, _FALLBACK_SPECS["Violin"])
        rolloff, odd_boost, *_, formants = spec
        dyn = (float(velocity) - 80.0) / 36.0  # -1..+1
        # Louder dynamics brighten upper harmonics (strongest in brass/strings).
        bright_slope = 0.28 if family in ("Horn", "Trumpet", "Trombone", "Tuba") else 0.16
        power = max(0.55, rolloff - bright_slope * dyn - (0.12 if attack_phase else 0.0))
        mag = np.power(h.astype(np.float64), -power)
        if odd_boost > 1.0:
            mag = np.where((h % 2) == 1, mag * odd_boost, mag)
        freqs = f0 * h
        formant_db = np.zeros_like(freqs, dtype=np.float64)
        for center, bw, boost in formants:
            formant_db += boost * np.exp(-0.5 * ((freqs - center) / max(20.0, bw)) ** 2)
        if family in ("Horn", "Trumpet", "Trombone", "Tuba"):
            # Brass bell radiation cutoff shifts smoothly with dynamic level.
            cutoff = (1600.0 if family in ("Horn", "Tuba") else 2600.0) * (1.0 + 0.55 * dyn)
            cutoff = max(450.0, cutoff)
            formant_db -= 9.0 * np.maximum(0.0, np.log2(np.maximum(freqs, 1.0) / cutoff))
        # Apply player tilt and per-harmonic body resonances identically to Library.
        correction = formant_db + player.tilt_db_per_octave * np.log2(h)
        n = min(len(h), len(player.harmonic_db))
        if n > 0:
            correction[:n] += np.asarray(player.harmonic_db[:n], dtype=np.float64)
        mag = mag * np.power(10.0, correction / 20.0)
        return norm(mag)

    def trajectory(self, note: Note, player: Player, *, previous: Note | None = None) -> Envelope:
        """Synthesize a deterministic 100 Hz control Envelope without external data."""
        family = player.family
        spec = _FALLBACK_SPECS.get(family, _FALLBACK_SPECS["Violin"])
        (
            _rolloff,
            _odd,
            rise,
            tail,
            sweep,
            rate,
            depth,
            flutter,
            level_db,
            decay,
            noise_level,
            _formants,
        ) = spec

        pluck = note.articulation == "pizzicato" or family in _PLUCKED_FAMILIES
        linked = note.articulation == "legato" and not pluck
        rng = random_stream(note, player, "fallback_motion")

        hold = note.duration_s * (0.53 if note.articulation == "short" else 1.0)
        if note.articulation == "pizzicato":
            rise = 0.005
            tail = max(0.32, tail * 2.2)
            decay = max(decay, 13.0)
            sweep = 4.0
        rise = min(hold * 0.5, max(0.003, rise * player.attack_scale * (0.37 if linked else 1.0)))
        tail = max(0.020, tail * player.release_scale)

        total_s = hold + tail
        t = np.linspace(0.0, total_s, max(5, round(total_s * 100) + 1))
        progress = np.minimum(1.0, t / max(hold, 1e-4))
        v = float(note.velocity)
        target_v = float(note.end_velocity if note.end_velocity is not None else note.velocity)
        vel_curve = v + progress * (target_v - v)

        if pluck:
            rate_eff = 0.0
            depth_eff = 0.0
        else:
            rate_eff = rate if player.vibrato_hz is None else player.vibrato_hz
            depth_eff = depth if player.vibrato_cents is None else player.vibrato_cents

        sweep_eff = sweep
        if linked and previous is not None and previous.chair == note.chair:
            gap = note.start_s - previous.start_s - previous.duration_s
            if abs(gap) <= 0.06:
                sweep_eff += float(np.clip((previous.pitch - note.pitch) * 12.0, -55.0, 55.0))

        z = gaussian_filter1d(rng.standard_normal((len(t), 4)), 2.8, axis=0) * 3.0
        dt = t[1] - t[0] if len(t) > 1 else 0.01
        phase = np.cumsum(rate_eff * (1.0 + 0.035 * z[:, 0])) * (dt * 2.0 * np.pi)
        vibrato = np.sin(phase + rng.uniform(-np.pi, np.pi)) * depth_eff
        vibrato *= np.clip((t - 0.04) / 0.15, 0.0, 1.0) * (1.0 + 0.11 * z[:, 1])
        drift = z[:, 2] * (1.8 if family in STRINGS else 0.9)
        if family in ("Organ", "Organ bass", "Percussion"):
            drift *= 0.05
        sweep_tau = 0.028 if family == "Timpani" else 0.034
        bend = sweep_eff * np.exp(-t / sweep_tau) + vibrato + drift
        cents = player.detune_cents + player.motion_scale * np.clip(bend, -100.0, 100.0)
        freq = hz(note.pitch + cents / 100.0, self.a4_hz)
        h = self._partials(float(np.max(freq)))
        f0_nom = float(hz(note.pitch, self.a4_hz))

        atk_shape = self._harmonic_shape(family, f0_nom, v, player, h, attack_phase=True)
        sus_start = self._harmonic_shape(family, f0_nom, v, player, h, attack_phase=False)
        sus_end = (
            sus_start
            if target_v == v
            else self._harmonic_shape(family, f0_nom, target_v, player, h, attack_phase=False)
        )
        blend = np.exp(-t[:, None] / max(0.01, rise * 1.3))
        shape = atk_shape[None, :] * blend + (1.0 - blend) * (
            sus_start[None, :] + progress[:, None] * (sus_end - sus_start)[None, :]
        )
        if player.motion_scale > 0.0:
            rough = gaussian_filter1d(rng.normal(size=shape.shape), 1.8, axis=0)
            shape *= np.exp(player.motion_scale * (0.14 * rough + 0.02 * z[:, 1:2] * np.log2(h)))
        if pluck:
            damp_rate = 2.8 if family == "Timpani" else 2.3
            shape *= np.exp(-damp_rate * t[:, None] * np.log2(h))
        shape = norm(shape)

        # Band-shaped excitation noise (mallet thump for timpani, air for winds, rosin for strings).
        band_weights = np.array([0.15, 0.25, 0.35, 0.45, 0.40, 0.28, 0.14], dtype=np.float64)
        if family == "Timpani":
            band_weights = np.array([0.85, 0.70, 0.35, 0.15, 0.08, 0.03, 0.01])
        elif family == "Percussion":
            band_weights = np.array([0.45, 0.65, 0.85, 0.95, 0.90, 0.75, 0.50])
        elif family in ("Flute", "Piccolo"):
            band_weights = np.array([0.05, 0.10, 0.22, 0.45, 0.65, 0.55, 0.30])
        elif family in ("Harp", "Harp bass"):
            band_weights = np.array([0.10, 0.20, 0.30, 0.30, 0.20, 0.10, 0.05])
        band_weights = band_weights / max(1e-9, np.linalg.norm(band_weights))
        attack_burst = np.exp(-t[:, None] / (0.024 if pluck else max(0.035, rise * 1.4)))
        sustain_noise = 0.0 if pluck else 0.35
        noise = (
            noise_level
            * player.noise_scale
            * (attack_burst + sustain_noise)
            * band_weights[None, :]
        )
        noise[:, NOISE_EDGES[:-1] >= self.sample_rate * 0.48] = 0.0

        gain_db = level_db + 0.22 * (vel_curve - 80.0)
        gain_db += player.motion_scale * flutter * z[:, 3]
        gain_db -= decay * t
        gain = 0.055 * np.power(10.0, gain_db / 20.0)
        gain *= np.sin(np.minimum(1.0, t / max(rise, 0.001)) * np.pi / 2.0) ** 2
        gain *= np.cos(np.clip((t - hold) / tail, 0.0, 1.0) * np.pi / 2.0) ** 2
        if note.articulation == "accent":
            gain *= 1.0 + 0.55 * np.exp(-t / 0.09)
        gain[-1] = 0.0
        return Envelope(
            t,
            freq,
            shape * gain[:, None] * np.sqrt(2.0),
            noise * gain[:, None],
        )


class AcousticBackend:
    """Unified interface to experiments.library.play.Library with explicit honest fallback."""

    def __init__(
        self,
        bank_path: str | Path | None = None,
        *,
        sample_rate: int = 24000,
        a4_hz: float = 440.0,
        allow_fallback: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.a4_hz = a4_hz
        self.allow_fallback = allow_fallback
        self.bank_path = None if bank_path is None else str(Path(bank_path))
        self.library: Library | None = None
        if bank_path is not None:
            resolved = Path(bank_path)
            if not resolved.is_file():
                raise FileNotFoundError(f"Instrument bank not found: {resolved}")
            self.library = Library(resolved, sample_rate=sample_rate, a4_hz=a4_hz)
        self.fallback = FallbackEngine(sample_rate=sample_rate, a4_hz=a4_hz)

    @property
    def max_release_s(self) -> float:
        """Interpolation never exceeds the longest fitted release in the bank."""
        if self.library is None:
            return 0.0
        return float(self.library._controls[..., 1].max())

    @property
    def library_sha256(self) -> str | None:
        return None if self.library is None else self.library.digest

    @property
    def library_instruments(self) -> tuple[str, ...]:
        return () if self.library is None else self.library.instruments

    def has_library_voice(self, family: str, *, pizzicato: bool = False) -> bool:
        if self.library is None:
            return False
        key = family + ("/pizzicato" if pizzicato else "")
        return key in self.library._index

    def resolve(self, family: str, articulation: str = "normal") -> VoiceResolution:
        """Report honestly whether a family uses the learned library or deterministic fallback."""
        pluck = articulation == "pizzicato"
        if self.library is not None and self.has_library_voice(family, pizzicato=pluck):
            voice_name = family + ("/pizzicato" if pluck else "")
            return VoiceResolution("library", voice_name, None)
        if not self.allow_fallback:
            raise ValueError(
                f"Instrument '{family}' (articulation={articulation}) unavailable in library "
                "and fallback is disabled"
            )
        if self.library is None:
            reason = "no_library_bank_configured"
        elif pluck and self.has_library_voice(family, pizzicato=False):
            reason = f"missing_pizzicato_voice_for_{family}"
        else:
            reason = f"family_not_in_library:{family}"
        return VoiceResolution("fallback", f"fallback/{family}", reason)

    def trajectory(
        self,
        note: Note,
        player: Player,
        *,
        previous: Note | None = None,
    ) -> tuple[Envelope, VoiceResolution]:
        """Compute the 100 Hz control Envelope plus exact backend provenance."""
        res = self.resolve(player.family, note.articulation)
        if res.backend == "library" and self.library is not None:
            try:
                env = self.library.trajectory(note, player, previous=previous)
                return env, res
            except ValueError as exc:
                if not self.allow_fallback:
                    raise
                fb = VoiceResolution(
                    "fallback",
                    f"fallback/{player.family}",
                    f"library_out_of_band:{exc}",
                )
                return self.fallback.trajectory(note, player, previous=previous), fb
        return self.fallback.trajectory(note, player, previous=previous), res
