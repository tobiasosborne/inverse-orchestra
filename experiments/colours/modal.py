"""Portable damped resonances and stochastic attack bands for mallet and stick strokes."""

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from experiments.library import Note, Player
from experiments.library.features import hz
from experiments.library.play import random_stream

VERSION = "modes-1"
TIMES = np.array([0.012, 0.035, 0.090, 0.21, 0.45, 0.85, 1.55, 2.6])
BANDS = np.array([28, 55, 90, 135, 210, 310, 460, 680, 1000, 1480, 2200, 3200, 4800, 7100, 10500])
VELOCITIES = np.array([36, 60, 80, 98, 116])
PITCHES = np.arange(38, 58)
MODES = 24
ROUTES = {
    35: "Bass drum",
    36: "Bass drum",
    38: "Snare",
    40: "Snare",
    49: "Clash cymbals",
    57: "Clash cymbals",
}
TAIL = {"Timpani": 0.45, "Bass drum": 0.50, "Snare": 0.18, "Clash cymbals": 0.65}


def instrument(note, player):
    if player.family == "Percussion":
        return ROUTES.get(note.pitch)
    return player.family if player.family in TAIL else None


@lru_cache(maxsize=8)
def bands(sr):
    return [
        butter(2, (a, min(b, 0.475 * sr)), btype="bandpass", fs=sr, output="sos")
        if a < 0.475 * sr
        else None
        for a, b in pairwise(BANDS)
    ]


def strokes(note, player, rate=None):
    """A fixed hold with alternating mallets and a reproducible microtiming curve."""
    if rate is None:
        return [(note, 1.0)]
    if not 4 <= rate <= 24 or note.duration_s < 0.08:
        raise ValueError("A roll needs a rate in 4–24 Hz and a hold of at least 80 ms")
    rng = random_stream(note, player, "roll")
    on = 0.0
    sequence = []
    while on < note.duration_s - 0.018:
        target = note.end_velocity if note.end_velocity is not None else note.velocity
        v = round(note.velocity + (target - note.velocity) * on / note.duration_s)
        n = replace(
            note,
            start_s=note.start_s + on,
            duration_s=min(3.0, note.duration_s - on),
            velocity=v,
            end_velocity=None,
        )
        alternating = (-1) ** len(sequence)
        gain = (
            (1 + 0.05 * alternating)
            * np.clip(rng.normal(1, 0.045), 0.82, 1.18)
            / np.sqrt(rate * 0.25)
        )
        sequence.append((n, float(gain)))
        on += (1 + 0.024 * alternating + np.clip(rng.normal(0, 0.035), -0.10, 0.10)) / rate
    return sequence


def smooth_ends(y, sr):
    """A short raised-cosine taper leaves the attack transient intact."""
    n = min(round(0.002 * sr), len(y) // 2)
    if n:
        fade = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
        y[:n] *= fade
        y[-n:] *= fade[::-1]
    return y


def lerp(table, position, axis):
    f = np.interp(position, axis, np.arange(len(axis)))
    j = min(int(f), len(axis) - 2)
    return table[j] * (1 - (f - j)) + table[j + 1] * (f - j)


@dataclass(frozen=True)
class Response:
    frequencies: np.ndarray
    amplitude_db: np.ndarray
    level_db: float


class Drums:
    """The bank contains frequency ratios, band levels and decay curves only."""

    def __init__(self, path, *, sample_rate=24000, a4_hz=440):
        if not (8000 <= sample_rate <= 192000 and 400 <= a4_hz <= 480):
            raise ValueError("Invalid sample rate or tuning")
        self.sample_rate = sample_rate
        self.a4_hz = a4_hz
        with np.load(Path(path), allow_pickle=False) as archive:
            self.metadata = json.loads(str(archive["metadata"]))
            if self.metadata["version"] != VERSION:
                raise ValueError("Unsupported modal bank")
            self._grids = {}
            for name in self.metadata["voices"]:
                array = archive[name]
                expected = (
                    len(PITCHES) if name == "Timpani" else 1,
                    len(VELOCITIES),
                    1 + MODES + (MODES + len(BANDS) - 1) * len(TIMES),
                )
                if (
                    array.shape != expected
                    or not np.isfinite(array).all()
                    or np.any(array[..., 1 : 1 + MODES] <= 0)
                    or np.any(abs(array[..., 0]) > 48)
                    or np.any(array[..., 1 + MODES :] > 24)
                ):
                    raise ValueError(f"Bad modal grid for {name}")
                self._grids[name] = array

    def response(self, note, player, *, variant="full"):
        name = instrument(note, player)
        if name not in self._grids:
            raise ValueError("No matching percussion voice")
        if variant not in ("full", "integer", "fixed_dynamic", "fixed_decay"):
            raise ValueError("Unknown synthesis condition")
        table = self._grids[name]
        grid = lerp(table, note.pitch, PITCHES) if name == "Timpani" else table[0]
        row = lerp(grid, note.velocity, VELOCITIES)
        level = float(row[0])
        if variant == "fixed_dynamic":
            row = lerp(grid, 80, VELOCITIES)
        f = row[1 : MODES + 1].astype(float)
        if name == "Timpani":
            if variant == "integer":
                f = np.maximum(1, np.rint(f))
            f *= float(hz(note.pitch, self.a4_hz))
        f *= 2 ** (player.detune_cents / 1200)
        db = row[MODES + 1 :].reshape(len(TIMES), -1).astype(float)
        if variant == "fixed_decay":
            db = db[1:2] - 11.5 * (TIMES[:, None] - TIMES[1])
        return Response(f, db, level)

    def strike(self, note: Note, player: Player, *, variant="full"):
        name = instrument(note, player)
        profile = self.response(note, player, variant=variant)
        sr = self.sample_rate
        tail = TAIL[name] * player.release_scale
        t = np.arange(round((note.duration_s + tail) * sr)) / sr
        # Fitted knot levels interpolate in dB. Free vibration continues
        # beyond the last point with a positive, bounded damping rate.
        age = t / player.release_scale
        last = profile.amplitude_db[-1]
        rate = np.clip((profile.amplitude_db[-2] - last) / (TIMES[-1] - TIMES[-2]), 6, 36)
        rng = random_stream(note, player, "membrane")
        strength = 0.055 * 10 ** (profile.level_db / 20)
        bend = 18 * (note.velocity / 100) * player.motion_scale if name == "Timpani" else 0
        phase_time = t + (bend * np.log(2) / 1200) * 0.038 * (1 - np.exp(-t / 0.038))
        y = np.zeros_like(t)
        for k, levels in enumerate(profile.amplitude_db.T):
            if levels.max() < -57:
                continue
            db = np.interp(age, TIMES, levels) - rate[k] * np.maximum(0, age - TIMES[-1])
            envelope = np.exp(db * (np.log(10) / 20))
            if k < MODES:
                f = profile.frequencies[k] * 2 ** (rng.normal(0, 1.6) * player.motion_scale / 1200)
                if f > 0.46 * sr:
                    continue
                tilt = player.tilt_db_per_octave * np.log2(f / 250)
                angle = 2 * np.pi * f * phase_time + rng.uniform(-np.pi, np.pi)
                y += np.sin(angle) * envelope * (np.sqrt(2) * 10 ** (tilt / 20))
            elif player.noise_scale > 0:
                filt = bands(sr)[k - MODES]
                if filt is not None:
                    noise = sosfilt(filt, rng.standard_normal(len(y)))
                    y += noise * envelope * player.noise_scale / max(np.std(noise), 1e-8)
        rise = (0.004 if name == "Timpani" else 0.002) * player.attack_scale
        gain = np.sin(np.clip(t / rise, 0, 1) * np.pi / 2) ** 2
        gain *= np.cos(np.clip((t - note.duration_s) / tail, 0, 1) * np.pi / 2) ** 2
        return smooth_ends(y * gain * strength, sr).astype(np.float32)

    def tone(self, note, player, *, roll_hz=None, variant="full"):
        if roll_hz is None:
            return self.strike(note, player, variant=variant)
        return combine_roll(
            note,
            player,
            roll_hz,
            self.sample_rate,
            lambda n: self.strike(n, player, variant=variant),
        )


def combine_roll(note, player, rate, sr, render):
    y = np.zeros(round((note.duration_s + player.release_scale) * sr) + 2, np.float32)
    last = 0
    for hit, gain in strokes(note, player, rate):
        start = round((hit.start_s - note.start_s) * sr)
        x = render(hit)
        last = max(last, start + len(x))
        y[start : start + len(x)] += gain * x
    return y[:last]
