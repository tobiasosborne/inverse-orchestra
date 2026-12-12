"""Small additive instrument library with independent score and player state.

This is a deterministic dry renderer. A Player modifies a shared timbre
without editing its source bank or the note events assigned to its chair.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from orchestra.parts import PARTS

# Hand-designed priors for the data-free control. These are not measurements.
# Key, spectral slope (dB/octave), formant (Hz), rise and release (seconds).
SHAPES = {
    "Violin": (-6.0, 2650, 0.048, 0.11),
    "Viola": (-7.0, 1650, 0.062, 0.13),
    "Cello": (-7.5, 930, 0.074, 0.16),
    "Oboe": (-5.0, 1280, 0.036, 0.09),
    "Clarinet": (-7.0, 1450, 0.040, 0.09),
    "Horn": (-9.0, 760, 0.078, 0.16),
    "Trombone": (-6.0, 980, 0.060, 0.13),
}
FAMILIES = {part.name: i for i, part in enumerate(PARTS) if part.name in SHAPES}
VELOCITIES = (48, 86, 116)
VERSION = "additive-v1"


@dataclass(frozen=True)
class Note:
    chair: str
    pitch: int
    start_s: float
    duration_s: float
    velocity: int = 80
    articulation: Literal["normal", "short", "accent"] = "normal"

    def __post_init__(self):
        if (
            not self.chair
            or not isinstance(self.pitch, int)
            or not isinstance(self.velocity, int)
            or not (0 <= self.pitch <= 127 and 1 <= self.velocity <= 127)
        ):
            raise ValueError("Invalid chair, MIDI pitch or velocity")
        if not (
            np.isfinite([self.start_s, self.duration_s]).all()
            and self.start_s >= 0
            and self.duration_s > 0
        ):
            raise ValueError("Invalid onset or duration")
        if self.articulation not in ("normal", "short", "accent"):
            raise ValueError("Unsupported articulation")


@dataclass(frozen=True)
class Player:
    family: str
    tilt_db_per_octave: float = 0.0
    detune_cents: float = 0.0
    vibrato_hz: float = 5.5
    vibrato_cents: float = 0.0
    attack_scale: float = 1.0
    harmonic_db: tuple[float, ...] = ()

    def __post_init__(self):
        if len(self.harmonic_db) > 40 or any(not abs(x) <= 8 for x in self.harmonic_db):
            raise ValueError("Invalid harmonic corrections")
        object.__setattr__(self, "harmonic_db", tuple(self.harmonic_db))
        if self.family not in SHAPES:
            raise ValueError(f"Unknown instrument {self.family!r}")
        if not (
            -6 <= self.tilt_db_per_octave <= 6
            and abs(self.detune_cents) <= 100
            and 0 <= self.vibrato_hz <= 12
            and 0 <= self.vibrato_cents <= 100
            and 0.25 <= self.attack_scale <= 4
        ):
            raise ValueError("Player controls outside supported range")


class Library:
    """Optional measured profiles use the layout produced by inverse.instruments."""

    def __init__(self, path: Path | None = None, *, sample_rate=24000, a4_hz=440.0):
        if (
            not isinstance(sample_rate, int)
            or not 8000 <= sample_rate <= 192000
            or not 400 <= a4_hz <= 480
        ):
            raise ValueError("Unsupported sample rate or tuning")
        self.sample_rate = sample_rate
        self.a4_hz = a4_hz
        self.bank = None
        self.origin = "procedural"
        if path is not None:
            with np.load(path, allow_pickle=False) as archive:
                bank = archive["envelopes"]
            if (
                bank.shape != (len(PARTS), 128, len(VELOCITIES), 2, 40)
                or not np.isfinite(bank).all()
                or np.any(bank < 0)
            ):
                raise ValueError("Unexpected harmonic profiles")
            self.bank = bank
            self.bank.flags.writeable = False
            self.origin = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()

    def metadata(self):
        return {
            "version": VERSION,
            "origin": self.origin,
            "sample_rate": self.sample_rate,
            "a4_hz": self.a4_hz,
        }

    def profile(self, note, player, partials, f0):
        slope, center, _, _ = SHAPES[player.family]
        if self.bank is None:
            # One broad resonance over a pitched harmonic roll-off.
            body = 10 ** ((slope + 0.03 * (note.velocity - 80)) * np.log2(partials) / 20)
            body *= 1 + 2.6 * np.exp(-0.5 * (np.log2(f0 * partials / center) / 0.52) ** 2)
            if player.family == "Clarinet":
                body[partials % 2 == 0] *= 0.16
            shape = np.stack([body * partials**0.4, body])
        else:
            bank = self.bank[FAMILIES[player.family], note.pitch]
            v = np.interp(note.velocity, VELOCITIES, np.arange(len(VELOCITIES)))
            i = min(int(v), len(VELOCITIES) - 2)
            shape = ((1 - (v - i)) * bank[i] + (v - i) * bank[i + 1])[:, : len(partials)].astype(
                float
            )
        shape *= 10 ** (player.tilt_db_per_octave * np.log2(partials) / 20)
        if player.harmonic_db:
            corrections = np.zeros(40)
            corrections[: len(player.harmonic_db)] = player.harmonic_db
            shape *= 10 ** (corrections[np.asarray(partials, dtype=int) - 1] / 20)
        return shape / np.maximum(np.linalg.norm(shape, axis=1, keepdims=True), 1e-12)

    def tone(self, note, player):
        sr = self.sample_rate
        _, _, rise, release = SHAPES[player.family]
        length = note.duration_s * (0.55 if note.articulation == "short" else 1)
        rise = min(length * 0.6, rise * player.attack_scale)
        t = np.arange(round((length + release) * sr)) / sr
        f0 = self.a4_hz * 2 ** ((note.pitch - 69 + player.detune_cents / 100) / 12)
        # Keep the entire modulated partial below Nyquist.
        top = f0 * 2 ** (player.vibrato_cents / 1200)
        h = np.arange(1, min(40, int(0.46 * sr / top)) + 1)
        if not len(h):
            raise ValueError("Fundamental lies outside the rendering band")
        attack, body = self.profile(note, player, h, f0)
        vibrato = np.sin(2 * np.pi * player.vibrato_hz * t) * np.clip((t - 0.05) / 0.12, 0, 1)
        hz = f0 * np.exp2(vibrato * player.vibrato_cents / 1200)
        phase = np.cumsum(hz) * 2 * np.pi / sr
        # Different chairs have distinct, stable phase offsets even in unison.
        seed = int.from_bytes(hashlib.sha256(note.chair.encode()).digest()[:8], "big")
        offsets = np.random.default_rng(seed).uniform(-np.pi, np.pi, len(h))
        blend = np.exp(-t / max(rise, 0.005))
        y = np.zeros_like(t)
        for j, k in enumerate(h):
            y += (body[j] + blend * (attack[j] - body[j])) * np.sin(phase * k + offsets[j])
        gain = np.sin(0.5 * np.pi * np.minimum(1, t / rise)) ** 2
        gain *= np.cos(0.5 * np.pi * np.clip((t - length) / release, 0, 1)) ** 2
        if note.articulation == "accent":
            gain *= 1 + 0.65 * np.exp(-t / 0.09)
        return (0.075 * (note.velocity / 90) ** 1.4 * gain * y).astype(np.float32)

    def render(self, notes, players, seconds):
        """One mono stem per chair. A fixed horizon keeps alternatives aligned."""
        count = round(seconds * self.sample_rate)
        if count <= 0:
            raise ValueError("Invalid render duration")
        stems = {key: np.zeros(count, np.float32) for key in players}
        for note in notes:
            if note.chair not in players:
                raise ValueError(f"No player for {note.chair}")
            start = round(note.start_s * self.sample_rate)
            if round((note.start_s + note.duration_s) * self.sample_rate) > count:
                raise ValueError("Render duration would truncate a written note")
            samples = self.tone(note, players[note.chair])
            n = min(len(samples), count - start)
            stems[note.chair][start : start + n] += samples[:n]
        return stems
