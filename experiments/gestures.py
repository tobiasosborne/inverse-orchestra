"""Optional, score-dependent wind-player sounds. Never used to score candidate notes."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt, stft

from .wind import PARTS, RATE

EDGES = (220, 450, 750, 1150, 1750, 2550, 3550, 5200, 7600, 11000)
FILTERS = [
    butter(2, band, btype="bandpass", fs=RATE, output="sos") for band in itertools.pairwise(EDGES)
]
# Approximate resonance centers for key pads, valve stops and slide friction.
HARDWARE = (2100, 1750, 1330, 1050, 740, 670, 930, 540)


@dataclass(frozen=True)
class Air:
    levels: tuple[float, ...]
    relative_db: float
    frames: int


def calibrate(audio, notes):
    """Estimate a broad spectral shape from non-tonal sound in calibration gaps.

    Gap activity is a proxy. No annotated inhale, recorded phrase, or phase
    information is retained. The transfer score never enters this calculation.
    """
    freq, t, z = stft(audio, RATE, nperseg=1024, noverlap=803)
    power = abs(z) ** 2
    total = power.sum(axis=0)
    active = np.zeros(len(t), bool)
    rest = np.zeros(len(t), bool)
    for start, duration in notes:
        active |= (t > start + 0.08) & (t < start + duration - 0.08)
    for (a, d), (b, _) in itertools.pairwise(notes):
        if b - a - d > 0.2:
            rest |= (t > a + d + 0.04) & (t < b - 0.04)
    upper = power[(freq > 600) & (freq < 9800)]
    audible = upper.sum(axis=0)
    diffuse = rest & (upper.max(axis=0) < 0.31**2 * audible) & (audible > 0.35**2 * total)
    if diffuse.sum() < 12 or not active.any() or np.median(total[active]) <= 0:
        raise ValueError("Insufficient calibration gaps or sustained notes")
    bands = np.array(
        [power[(freq >= a) & (freq < b)].sum(axis=0) for a, b in itertools.pairwise(EDGES)]
    )
    floor = np.quantile(bands[:, rest], 0.10, axis=1)
    # Favor sustained air over isolated transients or room tone.
    lo, hi = np.quantile(audible[diffuse], [0.5, 0.95])
    selected = diffuse & (audible >= lo) & (audible <= hi)
    excess = np.maximum(0, np.median(bands[:, selected], axis=1) - floor)
    energy = excess.sum()
    if not energy > 0:
        raise ValueError("No sound above the estimated floor")
    relative = 10 * np.log10(energy / np.median(total[active]))
    return Air(tuple(np.sqrt(excess / energy).tolist()), float(relative), int(diffuse.sum()))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=float))))


def air_sound(n, profile, rng, attack):
    """Synthesize moving, colored turbulence, with different attack and intake shapes."""
    u = np.linspace(0, 1, n)
    mix = np.zeros(n)
    tilt = rng.uniform(-0.45, 0.45) + (0.32 if attack else 0)
    for i, (band, level) in enumerate(zip(FILTERS, profile.levels, strict=True)):
        if level <= 0:
            continue
        noise = sosfilt(band, rng.standard_normal(n))
        # The spectral balance moves as the mouth opens and closes.
        motion = np.exp((i - 4) * 0.17 * (tilt + 0.8 * np.sin(np.pi * u)))
        mix += level * noise * motion / max(1e-10, rms(noise))
    motion = gaussian_filter1d(rng.standard_normal(n), sigma=RATE * 0.002)
    mix *= np.exp(np.clip(motion * 2.7, -0.65, 0.65))
    if attack:
        envelope = u**0.8 * (1 - u) ** 3.5
    else:
        envelope = u ** rng.uniform(0.65, 1.35) * (1 - u) ** rng.uniform(0.84, 1.9)
    mix *= envelope
    return mix / max(1e-10, rms(mix))


def contact(n, part, rng):
    """A damped impact with a softer secondary bounce, or a short slide sound."""
    t = np.arange(n) / RATE
    center = HARDWARE[part] * rng.uniform(0.84, 1.17)
    if PARTS[part] == "Trombone":
        y = sosfilt(FILTERS[1], rng.standard_normal(n)) * np.sin(np.pi * t / t[-1]) ** 2
    else:
        y = np.zeros(n)
        for delay, gain in ((0, 1), (rng.uniform(0.003, 0.011), rng.uniform(0.12, 0.45))):
            a = np.maximum(0, t - delay)
            for ratio, level in ((0.53, 0.65), (1.0, 1.0), (2.31, 0.45), (3.86, 0.18)):
                hz = center * ratio * rng.uniform(0.94, 1.06)
                y += (
                    gain
                    * level
                    * np.sin(2 * np.pi * hz * a)
                    * np.exp(-a / rng.uniform(0.001, 0.004))
                )
            y += gain * 0.6 * rng.normal(size=n) * np.exp(-a / 0.0014) * (a > 0)
        y *= np.clip(t / 0.00027, 0, 1) * np.clip((t[-1] - t) / 0.004, 0, 1)
    return y / max(1e-10, np.max(abs(y)))


def gestures(ledger, profiles, stems, seed):
    """Generate three mono-per-chair layers against a fixed, already played score."""
    layers = {k: np.zeros_like(stems) for k in ("breath", "attack", "action")}
    trace = []
    for part, name in enumerate(PARTS):
        line = [n for n in ledger if n["part"] == part]
        if not line:
            continue
        profile = profiles[name]
        # Independent streams keep note generation and the other layers fixed.
        breath, attack, action = [np.random.default_rng(seed + 10 * part + k) for k in range(3)]
        sample_rms = []
        for e in line:
            a = round(e["start"] * RATE)
            b = a + round(e["duration"] * RATE)
            sample_rms.append(rms(stems[part, a:b]))
        typical = np.median(sample_rms)
        level = typical * 10 ** (np.clip(profile.relative_db, -43, -31) / 20)
        last_breath = -np.inf
        end = 0.0
        for j, e in enumerate(line):
            start = e["start"]
            gap = start - end
            previous = line[j - 1] if j else None
            spent = min(1.0, previous["load"] + previous["duration"] / 7) if previous else 0.6
            # A rest is an opportunity, not an instruction to breathe on every beat.
            if gap >= 0.175 and (
                j == 0 or start - last_breath > 2.2 and (spent > 0.27 or gap > 0.65)
            ):
                stop = start - breath.uniform(0.028, 0.066)
                duration = min(stop - end - 0.02, breath.uniform(0.22, 0.38) * (0.8 + 0.45 * spent))
                n = round(duration * RATE)
                a = round(stop * RATE) - n
                y = air_sound(n, profile, breath, False)
                strength = level * (0.8 + 0.65 * spent) * breath.uniform(0.85, 1.2)
                layers["breath"][part, a : a + n] += y * strength
                trace.append((part, j, "breath", a, n))
                last_breath = start

            leap = abs(e["pitch"] - previous["pitch"]) if previous else 0
            # A fresh entry excites more turbulent air than a legato change.
            size = attack.uniform(0.042, 0.083) * (0.78 if gap < 0.1 else 1.15)
            n = round(RATE * size)
            a = round((start - attack.uniform(0.009, 0.026)) * RATE)
            intensity = 1.35 if gap > 0.12 else 0.74 if leap == 0 else 0.44
            layers["attack"][part, a : a + n] += (
                air_sound(n, profile, attack, True) * level * intensity
            )
            trace.append((part, j, "attack", a, n))

            if previous and leap and action.random() < min(0.92, 0.44 + 0.065 * leap):
                slide = name == "Trombone"
                n = round(RATE * (action.uniform(0.055, 0.105) if slide else 0.028))
                a = round(start * RATE) - round(n * (0.95 if slide else action.uniform(0.28, 1.25)))
                gain = typical * action.uniform(0.024, 0.068) * (0.38 if slide else 1.0)
                layers["action"][part, a : a + n] += gain * contact(n, part, action)
                trace.append((part, j, "action", a, n))
            end = start + e["duration"]
    return layers, trace
