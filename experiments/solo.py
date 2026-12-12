"""Resynthesize short mono performances from explicit controls, or a sparse FFT."""

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import median_filter
from scipy.signal import stft

from .oboe import RATE, frequency

SIZE = 1024
HOP = 256
FFT = 8192
WINDOW = np.hanning(SIZE + 1)[:-1]
TIME = np.arange(-SIZE // 2, SIZE // 2) / RATE


def frames(x, size=SIZE):
    pad = size // 2
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, pad), size)[::HOP]


def assemble(chunks, n, weight):
    y = np.zeros(n + SIZE)
    den = np.zeros_like(y)
    for i, chunk in enumerate(chunks):
        idx = slice(i * HOP, i * HOP + SIZE)
        y[idx] += chunk * WINDOW
        den[idx] += weight
    mid = slice(SIZE // 2, SIZE // 2 + n)
    return y[mid] / np.maximum(den[mid], 1e-10)


def pitch(x):
    """Estimate a continuous solo contour from peaks at a common spacing."""
    candidates = np.arange(57.5, 92.51, 0.05)
    hs = np.arange(1, 11)
    idx = np.rint(frequency(candidates[:, None]) * hs * FFT / RATE).astype(int)
    votes = []
    for part in np.array_split(frames(x, 2 * SIZE), 1 + len(x) // (64 * HOP)):
        mag = abs(rfft(part * np.hanning(2 * SIZE), FFT))
        scores = np.sum(np.sqrt(mag[:, idx]) / hs**0.32, axis=2)
        votes.extend(candidates[scores.argmax(axis=1)])
    return frequency(median_filter(votes, size=3))


def analyze(x, hz, width=40):
    """Project onto partials, interpolating the centered complex spectrum."""
    partials = hz[:, None] * np.arange(1, width + 1)
    if len(hz) != len(x) // HOP + 1:
        raise ValueError("Incorrect frame count")
    result = []
    for block in np.array_split(np.arange(len(hz)), 1 + len(hz) // 64):
        y = frames(x)[block] * WINDOW
        spectrum = rfft(np.roll(np.pad(y, ((0, 0), (0, FFT - SIZE))), -SIZE // 2, axis=1))
        z = np.minimum(partials[block] * FFT / RATE, FFT // 2 - 1)
        low = z.astype(int)
        frac = z - low
        i = np.arange(len(block))[:, None]
        result.append(spectrum[i, low] * (1 - frac) + spectrum[i, low + 1] * frac)
    return np.vstack(result) * (2 / WINDOW.sum()) * (partials < 0.49 * RATE)


def render(hz, coeff, n):
    """The renderer sees fundamental frequencies and complex amplitudes only."""
    wave = np.zeros((len(hz), SIZE))
    for block in np.array_split(np.arange(len(hz)), 1 + len(hz) // 64):
        angle = 2 * np.pi * hz[block, None] * TIME
        step = np.exp(1j * angle)
        carrier = step.copy()
        chunk = np.zeros_like(angle)
        for c in coeff[block].T:
            chunk += (c[:, None] * carrier).real
            carrier *= step
        wave[block] = chunk
    return assemble(wave, n, WINDOW)


def player_controls(model, hz, c):
    """Borrow phase and a single level per frame. Predict the harmonic balance."""
    pitch = 69 + 12 * np.log2(hz / 440)
    shape = model.predict(pitch, 0)
    return (
        np.linalg.norm(c, axis=1, keepdims=True)
        * shape
        * np.exp(1j * np.angle(c[:, : shape.shape[1]]))
    )


def sparse(x, k):
    """Codec control. Store k complex bins and their integer indices per frame."""
    s = rfft(frames(x) * WINDOW)
    if not 0 < k <= s.shape[1]:
        raise ValueError("Invalid bin budget")
    idx = np.argpartition(abs(s), -k, axis=1)[:, -k:]
    return idx, np.take_along_axis(s, idx, axis=1)


def decode(idx, values, n):
    s = np.zeros((len(idx), SIZE // 2 + 1), complex)
    np.put_along_axis(s, idx, values, axis=1)
    return assemble(irfft(s), n, WINDOW**2)


def spectra(x):
    return [abs(stft(x, RATE, nperseg=n, noverlap=n * 3 // 4)[2]) for n in (512, 2048, 8192)]


def loss(target, x, reference=None):
    if reference is None:
        reference = spectra(target)

    def ratio(a, b):
        return float(np.sum((a - b) ** 2) / max(1e-15, np.sum(a * a)))

    pcm = ratio(target, x)
    fourier = np.mean([ratio(a, b) for a, b in zip(reference, spectra(x), strict=True)])
    return {"wave": pcm, "spectrum": fourier, "objective": float((pcm + fourier) / 2)}


def refine(x, hz, c, steps=6):
    """Accept an update only when the combined measured loss decreases."""
    y = render(hz, c, len(x))
    reference = spectra(x)
    history = [loss(x, y, reference)]
    for _ in range(steps):
        delta = analyze(x - y, hz, c.shape[1])
        for scale in (1.0, 0.5, 0.25):
            trial = c + scale * delta
            candidate = render(hz, trial, len(x))
            score = loss(x, candidate, reference)
            if score["objective"] < history[-1]["objective"]:
                y, c = candidate, trial
                history.append(score)
                break
        else:
            break
    return c, y, history


def level_match(signals):
    """Equal RMS at a shared peak ceiling. Fade both edges for looping."""
    n = len(signals[0])
    fade = min(n // 2, round(RATE * 0.01))
    env = np.ones(n)
    env[:fade] = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
    env[-fade:] = env[:fade][::-1]
    audio = np.stack(signals) * env
    rms = np.sqrt((audio**2).mean(axis=1, keepdims=True))
    if not np.all(np.isfinite(rms)) or np.any(rms < 1e-8):
        raise ValueError("Silent or nonfinite signal")
    audio /= rms
    return 0.85 * audio / np.max(abs(audio))
