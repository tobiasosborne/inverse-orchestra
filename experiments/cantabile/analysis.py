"""Pitch and band-limited harmonic measurements of isolated vocalises, all at 24 kHz."""

from dataclasses import dataclass

import numpy as np
import soundfile as sf
import soxr
from scipy import fft
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d
from scipy.signal import butter, detrend, sosfiltfilt

RATE = 24000
HOP = 240
FLOOR = 33
CEILING = 84
LIMIT = 10000.0
PARTIALS = 128
CYCLE = np.arange(1, PARTIALS + 1, dtype=float)


def hz(pitch):
    return 440.0 * np.exp2((np.asarray(pitch) - 69) / 12)


def source_wave(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono vocal exercise")
    y = soxr.resample(x, sr, RATE)
    return sosfiltfilt(butter(3, 40.0, btype="highpass", fs=RATE, output="sos"), y).astype(
        np.float32
    )


def frames(x, width, hop):
    padded = np.pad(x, (width // 2, width // 2))
    return np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]


def tracking(x, expected=None):
    """Normalized short-time autocorrelation with a mild preference for the first peak."""
    down = soxr.resample(x, RATE, RATE // 2)
    y = frames(down, 720, HOP // 2)
    window = np.hanning(y.shape[1]).astype(np.float32)
    y = (y - y.mean(axis=1, keepdims=True)) * window
    spectrum = fft.rfft(y, n=2048)
    ac = fft.irfft(spectrum.real**2 + spectrum.imag**2)[:, :256]
    shape = np.correlate(window, window, "full")[len(window) - 1 : len(window) + 255]
    level = np.sqrt(np.maximum(ac[:, 0], 0) / shape[0])
    ac = ac / shape
    ac /= np.maximum(ac[:, :1], 1e-12)
    lags = np.arange(9, 251)
    if expected is not None:
        # Only the synthetic commands have known pitches. Restrict the peak search
        # to their register so a bright vowel cannot select a different octave.
        lags = lags[abs(12 * np.log2((RATE // 2) / lags / hz(expected))) < 2.6]
    peaks = (ac[:, lags] >= ac[:, lags - 1]) & (ac[:, lags] > ac[:, lags + 1])
    score = np.where(peaks, np.minimum(1, ac[:, lags]) - 0.033 * np.log2(lags), -1e4)
    j = lags[score.argmax(axis=1)]
    i = np.arange(len(y))
    a, b, c = ac[i, j - 1], ac[i, j], ac[i, j + 1]
    sub = np.clip(0.5 * (c - a) / np.maximum(2 * b - a - c, 1e-9), -0.5, 0.5)
    frequency = (RATE // 2) / (j + sub)
    pitch = 69 + 12 * np.log2(frequency / 440)
    good = (
        (level > max(1e-6, np.quantile(level, 0.95) * 0.055))
        & (b >= 0.47)
        & (pitch >= FLOOR - 0.5)
        & (pitch < CEILING + 0.5)
    )
    if expected is not None:
        good = (
            (level > max(1e-6, np.quantile(level, 0.95) * 0.055))
            & (b >= 0.47)
            & (abs(pitch - expected) < 2.1)
        )
    return pitch, level, good


def harmonics(x, f0):
    """Integrate power near each harmonic, without counting a bin twice."""
    width = 1536
    frame = frames(x, width, 4 * HOP)[: len(f0)]
    f0 = f0[: len(frame)]
    window = np.hanning(width).astype(np.float32)
    spec = fft.rfft(frame * window, n=4096)
    power = spec.real**2 + spec.imag**2
    total = np.cumsum(power, axis=1, dtype=float)
    freq = f0[:, None] * CYCLE[None]
    margin = np.minimum(0.46 * f0[:, None], 25 + 0.019 * freq)
    lo = np.floor((freq - margin) * (4096 / RATE)).astype(int).clip(0, 2048)
    hi = np.floor((freq + margin) * (4096 / RATE)).astype(int).clip(0, 2048)
    idx = np.arange(len(frame))[:, None]
    tone = np.maximum(0, total[idx, hi] - total[idx, lo]) * (freq < LIMIT)
    tone /= np.maximum(tone.sum(axis=1, keepdims=True), 1e-12)
    return 10 * np.log10(tone.clip(min=1e-7))


def modulation(y):
    """Amplitude (peak cents) and main frequency of the vibrato band."""
    window = np.hanning(len(y))
    mag = abs(fft.rfft(detrend(y) * window, n=4096)) ** 2
    freqs = fft.rfftfreq(4096, 0.01)
    idx = (freqs >= 4) & (freqs <= 8)
    depth = 2 * np.sqrt(mag[idx].sum() / max(1, 4096 * (window @ window)))
    return depth, freqs[idx][np.argmax(mag[idx])]


def stable(pitch, active):
    """Extract voiced interiors and identify stretches long enough to measure vibrato."""
    voiced = np.flatnonzero(active)
    if not len(voiced):
        return pitch, active, np.empty((0, 4))
    center = median_filter(
        np.interp(np.arange(len(pitch)), voiced, pitch[voiced]), 21, mode="nearest"
    )
    span = maximum_filter1d(center, 11) - minimum_filter1d(center, 11)
    close = active & (abs(pitch - center) < 1.85)
    support = median_filter(close.astype(int), 11, mode="nearest").astype(bool) & (span < 1.4)
    good = close & minimum_filter1d(support.astype(int), 7, mode="nearest").astype(bool)
    anchors = center.copy()
    changes = np.flatnonzero(np.diff(np.r_[False, support, False].astype(int)))
    result = []
    for lo, hi in zip(changes[::2], changes[1::2], strict=True):
        if (
            hi - lo < 100
            or np.percentile(center[lo:hi], 90) - np.percentile(center[lo:hi], 10) > 1.30
        ):
            continue
        indices = np.flatnonzero(good[lo:hi]) + lo
        if len(indices) < 0.75 * (hi - lo):
            continue
        v = np.interp(np.arange(lo, hi), indices, pitch[indices]) * 100
        nominal = np.median(v) * 0.01
        anchors[lo:hi] = nominal
        depth, rate = modulation(v)
        onset = np.nan
        if depth >= 10:
            for i in range(0, min(80, len(v) - 42), 5):
                if modulation(v[i : i + 42])[0] > 0.55 * depth:
                    onset = (i + 10) * 0.01
                    break
        result.append((nominal, depth, rate, onset))
    return anchors, good, np.array(result, float).reshape(-1, 4)


@dataclass
class Observed:
    pitch: np.ndarray
    anchor: np.ndarray
    db: np.ndarray
    motion: np.ndarray
    active: int
    usable: int


def measure(x, expected=None):
    p, _, active = tracking(x, expected)
    anchor, steady, motion = stable(p, active)
    db = harmonics(x, hz(p[::4]))
    n = len(db)
    selected = steady[::4][:n]
    return Observed(
        p[::4][:n][selected],
        anchor[::4][:n][selected],
        db[selected],
        motion,
        int(active.sum()),
        int(selected.sum()),
    )
