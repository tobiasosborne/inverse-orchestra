"""Periodic glottal source with a moving minimum-phase tract and fresh aspiration."""

from functools import lru_cache

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt

from .phrase import CONTROL
from .voice import CYCLE, DYNAMICS, LIMIT, PARTIALS, VOWELS, bracket, source_db

TABLE = 1024


@lru_cache(maxsize=1)
def pressure_phase():
    """Differentiate an opening half-cosine and a faster cosine return.

    Register all cycles at closure so a change of open quotient does not
    move the main excitation pulse relative to the integrated fundamental.
    """
    t = np.arange(4096) / 4096
    waves = []
    for opened, fraction in ((0.706, 0.66), (0.635, 0.70), (0.55, 0.75)):
        peak = opened * fraction
        flow = np.where(
            t < peak,
            0.5 - 0.5 * np.cos(np.pi * t / peak),
            np.where(t < opened, np.cos(0.5 * np.pi * (t - peak) / (opened - peak)), 0.0),
        )
        pressure = fft.rfft(flow)[1 : PARTIALS + 1] * 1j * CYCLE
        waves.append(pressure * np.exp(2j * np.pi * opened * CYCLE))
    return np.unwrap(np.angle(waves), axis=0)


def tables(levels, velocity, f0, sr):
    """Make band-limited pressure cycles with continuous source and filter phase."""
    log_ratio = (levels - source_db(velocity)) * (np.log(10) / 20)
    gain = gaussian_filter1d(log_ratio, 0.7, axis=1)
    # Minimum phase from the even log spectrum. One row is a whole pulse period.
    cep = fft.irfft(np.column_stack((gain[:, 0], gain)), axis=1)
    cep[:, 1:PARTIALS] *= 2
    cep[:, PARTIALS + 1 :] = 0
    phase = fft.rfft(cep, axis=1).imag[:, 1:]
    j, a = bracket(velocity, DYNAMICS)
    theta = pressure_phase()
    phase += theta[j] * (1 - a[:, None]) + theta[j + 1] * a[:, None]
    amp = np.exp(levels * (np.log(10) / 20))
    freq = f0[:, None] * CYCLE
    cutoff = min(LIMIT, sr * 0.44)
    taper = np.clip((cutoff - freq) / (0.1 * cutoff), 0, 1)
    amp *= 0.5 - 0.5 * np.cos(np.pi * taper)
    amp /= np.maximum(np.linalg.norm(amp, axis=1, keepdims=True), 1e-8)
    spectrum = np.zeros((len(amp), PARTIALS + 1), complex)
    spectrum[:, 1:] = amp * np.exp(1j * phase)
    return fft.irfft(spectrum, n=TABLE, axis=1) * (TABLE / np.sqrt(2))


def levels(model, role, phrase, player, a4, variant):
    key = 69 + 12 * np.log2(phrase.f0_hz / a4)
    db = np.zeros((len(key), PARTIALS))
    for j, vowel in enumerate(VOWELS):
        use = np.flatnonzero(phrase.vowels[:, j] > 0)
        if len(use):
            y = model.spectrum(
                role,
                key[use],
                vowel,
                phrase.velocity[use],
                shift=player.tract_shift,
                variant=variant,
            )
            db[use] += y * phrase.vowels[use, j, None]
    return db + player.tilt_db_octave * np.log2(CYCLE)


def sample(phrase, db, sr, rng):
    """Interpolate one continuous oscillator in both pulse phase and control time."""
    seconds = np.arange(round(phrase.duration * sr)) / sr
    f = np.interp(seconds, phrase.time_s, phrase.f0_hz)
    cycle = (np.cumsum(f) / sr + rng.random()) % 1 * TABLE
    u = seconds * CONTROL
    t = np.minimum(u.astype(int), len(db) - 2)
    y = np.zeros_like(u)
    for start in range(0, len(db) - 1, 384):
        stop = min(len(db) - 1, start + 384)
        lo, hi = np.searchsorted(t, [start, stop])
        if lo >= hi:
            continue
        region = slice(start, stop + 1)
        bank = tables(db[region], phrase.velocity[region], phrase.f0_hz[region], sr)
        a = t[lo:hi] - start
        mix = u[lo:hi] - t[lo:hi]
        phase = cycle[lo:hi]
        j = phase.astype(int)
        h = (j + 1) % TABLE
        b = phase - j
        first = bank[a, j] * (1 - b) + bank[a, h] * b
        last = bank[a + 1, j] * (1 - b) + bank[a + 1, h] * b
        y[lo:hi] = first * (1 - mix) + last * mix
    return y, seconds


def air(length, sr, rng):
    filt = butter(2, (760, min(6950, 0.43 * sr)), fs=sr, btype="bandpass", output="sos")
    noise = sosfilt(filt, rng.standard_normal(length))
    return noise / max(np.std(noise), 1e-8)


def perform(bus, sr, model, role, phrase, player, rng, a4, variant):
    db = levels(model, role, phrase, player, a4, variant)
    sound, t = sample(phrase, db, sr, rng)
    start = round(phrase.start_s * sr)
    if not len(sound):
        return
    if player.breath_level:
        hiss = 0.007 + 0.047 * np.exp(-t / 0.055) + 0.021 * np.exp(-(phrase.duration - t) / 0.070)
        sound += hiss * player.breath_level * air(len(sound), sr, rng)
        for a, b in phrase.breaths:
            i, j = max(0, start + round(a * sr)), min(len(bus), start + round(b * sr))
            if j - i >= 4:
                breath = air(j - i, sr, rng)
                window = np.sin(np.linspace(0, np.pi, j - i)) ** 1.5
                bus[i:j] += 0.0034 * player.breath_level * breath * window
    sound *= np.interp(t, phrase.time_s, phrase.gain)
    sound[[0, -1]] = 0.0
    use = min(len(bus) - start, len(sound))
    if use > 0:
        bus[start : start + use] += sound[:use]
