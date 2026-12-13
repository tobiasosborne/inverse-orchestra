"""Waveform and profile controls that do not alter any score coordinates."""

from dataclasses import replace

import numpy as np
from scipy.fft import irfft, rfft

from .profile import ChairTone


def rotate_phase(take, seed):
    """Independent constant phase rotations, preserving each dry DFT magnitude.

    Use the rotation only for circular stress tests. Keep DC and
    Nyquist real. A stereo hall will still respond to changes in the
    interference of different players.
    """
    rng = np.random.default_rng(seed)
    signals = {}
    for name, x in sorted(take.stems.items()):
        z = rfft(x, workers=1)
        angle = rng.uniform(-np.pi, np.pi)
        stop = -1 if not len(x) % 2 else None
        z[1:stop] *= np.complex64(np.exp(1j * angle))
        signals[name] = irfft(z, n=len(x), workers=1)
    return replace(take, stems=signals)


def shift_target(x):
    """Preserve level and Fourier magnitudes but break chronological alignment."""
    return np.roll(x, round(len(x) * 0.38196601125), axis=0)


def rotate_players(profile):
    """Reassign relative gains and colors jointly while preserving the recorder."""
    tones = profile.chairs
    if len(tones) < 2:
        raise ValueError("A player permutation needs at least two fitted chairs")
    offset = len(tones) // 2
    other = tones[offset:] + tones[:offset]
    return replace(
        profile,
        chairs=tuple(
            ChairTone(c.chair, z.gain_db, z.color_db) for c, z in zip(tones, other, strict=True)
        ),
    )
