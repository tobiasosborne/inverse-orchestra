"""Role and vowel models shared by all simulated players, with no sampled waveforms."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np

VERSION = "inverse-orchestra/cantabile-1"
VOWELS = "aeiou"
ROLES = "SATB"
DYNAMICS = np.array([48.0, 78.0, 108.0])
GRID = np.arange(31.0, 86.01, 0.5)
RANGE = (33, 84)
LIMIT = 10000.0
PARTIALS = 128
CYCLE = np.arange(1, PARTIALS + 1, dtype=float)
# Broad speech-like starting positions in Hz for the first two resonances.
# The same starting tract is used for all playing levels.
VOWEL_PAIRS = np.array([[730, 1180], [465, 1860], [320, 2260], [495, 870], [350, 725]])
REGISTER = {"S": 0.18, "A": -0.18, "T": 0.24, "B": -0.24}


def hz(pitch, a4_hz=440):
    return a4_hz * np.exp2((np.asarray(pitch) - 69) / 12)


def source_db(velocity):
    """Pressure spectrum slope with a gentler closure at softer levels."""
    strength = np.clip((np.asarray(velocity) - 78) / 30, -1.0, 1.0)
    return (-8.7 + 1.9 * strength[..., None]) * np.log2(CYCLE)


def prior(group):
    """Fixed vowel resonances, with first-resonance tuning near the top of the range."""
    pitch = hz(GRID)[:, None]
    f = pitch * CYCLE
    scale = 1.09 if group == 0 else 0.96
    result = []
    for low, mid in VOWEL_PAIRS:
        first = np.maximum(scale * low, pitch * 1.025)
        second = np.maximum(scale * mid, first + 260)
        pressure = 0.0
        for center, width, gain in (
            (first, 115, 23),
            (second, 160, 20),
            (2730 * scale, 220, 15),
            (3320 * scale, 270, 13),
            (4400 * scale, 420, 9),
        ):
            distance = (f - center) / width
            pressure = pressure + gain / (1 + distance**2) ** 0.78
        result.append(source_db(DYNAMICS)[:, None] + pressure[None])
    return np.array(result)


def norm_db(x):
    return x - 10 * np.log10(np.sum(np.power(10, x / 10), axis=-1, keepdims=True).clip(min=1e-20))


def bracket(x, grid):
    pos = np.clip((np.asarray(x) - grid[0]) / (grid[1] - grid[0]), 0, len(grid) - 1)
    left = np.minimum(pos.astype(int), len(grid) - 2)
    return left, pos - left


def interpolate(table, pitch, velocity):
    """Bilinear interpolation on [level,pitch,parameter]."""
    i, a = bracket(velocity, DYNAMICS)
    j, b = bracket(pitch, GRID)
    lo = table[i, j] * (1 - b[..., None]) + table[i, j + 1] * b[..., None]
    hi = table[i + 1, j] * (1 - b[..., None]) + table[i + 1, j + 1] * b[..., None]
    return lo * (1 - a[..., None]) + hi * a[..., None]


class Voice:
    """Load verified response tables. No performer identifier is supported."""

    def __init__(self, path, digest):
        raw = Path(path).read_bytes()
        if not digest or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Unverified singing parameters")
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            self.meta = json.loads(str(archive["metadata"]))
            self.body = archive["body"].astype(np.float32)
            self.motion = archive["motion"].astype(np.float32)
        if not (
            self.meta["version"] == VERSION
            and self.body.shape == (2, 5, 3, len(GRID), PARTIALS)
            and self.motion.shape == (2, 3, len(GRID), 3)
            and np.isfinite(self.body).all()
            and np.isfinite(self.motion).all()
            and np.max(self.body) < 1
            and np.min(self.body) > -150
        ):
            raise ValueError("Bad singing parameters")
        self.fixed = np.stack([norm_db(prior(i)) for i in range(2)])
        self.pooled = self.body.mean(1)

    def spectrum(self, role, pitch, vowel, velocity=78, *, shift=0.0, variant="full"):
        """Relative harmonic levels in dB. Shift raises or lowers tract resonances in semitones."""
        group = 0 if role in ("S", "A") else 1
        query = np.asarray(pitch) - shift - REGISTER[role]
        q = np.full_like(velocity, 78, dtype=float) if variant == "middle" else velocity
        k = VOWELS.index(vowel)
        if variant == "fixed":
            return interpolate(self.fixed[group, k], query, q)
        if variant == "pooled":
            return interpolate(self.pooled[group], query, q)
        if variant not in ("full", "middle", "still"):
            raise ValueError("Unknown synthesis condition")
        return interpolate(self.body[group, k], query, q)

    def vibrato(self, role, pitch, velocity):
        return interpolate(self.motion[0 if role in ("S", "A") else 1], pitch, velocity)
