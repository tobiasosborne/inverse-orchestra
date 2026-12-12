"""Small, playable harmonic models with independent pitch and frequency features."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

H = np.arange(1, 17)
RATE = 44100
KINDS = ("mean", "dynamic", "smooth", "dense", "nearest")


def frequency(p):
    return 440 * 2 ** ((np.asarray(p) - 69) / 12)


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def decibels(amps):
    return 20 * np.log10(np.maximum(amps, 0.001))


def measure(audio, t, hz, duration):
    """Estimate a sustained profile from three short frames near the note center."""
    size = int(min(0.09, duration * 0.38) * RATE / 2)
    if size < 128 or hz <= 0:
        raise ValueError("Invalid pitch or duration")
    frames = []
    for offset in (-0.13, 0, 0.13):
        i = round((t + duration * offset) * RATE)
        w = audio[i - size : i + size]
        if len(w) != 2 * size:
            raise ValueError("Partial note window")
        mag = abs(np.fft.rfft(w * np.hanning(len(w)), 16384))
        grid = hz * 2 ** (np.linspace(-0.45, 0.45, 91) / 12)
        bins = np.rint(grid[:, None] * H * 16384 / RATE).astype(int)
        # One tuning estimate per frame, even when the fundamental is weak.
        a = mag[np.minimum(len(mag) - 1, bins)] * (bins < len(mag))
        chosen = a[np.sum(np.sqrt(a), axis=1).argmax()]
        frames.append(chosen)
    return norm(np.median(frames, axis=0))


def basis(p, d, kind):
    """Each training row describes a partial of one note."""
    h = np.tile(H, len(p))
    pitch = np.repeat(p, len(H))
    dyn = np.repeat(d, len(H))[:, None]
    ident = np.eye(len(H))[h - 1]
    cols = [4 * ident]
    if kind != "mean":
        cols.append(dyn * ident)
    if kind in ("smooth", "dense"):
        # A resonance at fixed Hz moves across harmonic indices as pitch changes.
        logf = np.log2(frequency(pitch) * h / 220)
        resonances = np.exp(-0.5 * ((logf[:, None] - np.arange(0, 6.51, 0.125)) / 0.145) ** 2)
        cols.extend([resonances, 0.5 * resonances * dyn])
        centers = np.arange(58, 94, 5)
        local = np.exp(-0.5 * ((pitch[:, None] - centers) / 4) ** 2)
        cols.append((local[:, :, None] * ident[:, None, :]).reshape(len(h), -1))
        if kind == "dense":
            local = np.exp(-0.5 * ((pitch[:, None] - np.arange(58, 93)) / 0.65) ** 2)
            cols.append(2 * (local[:, :, None] * ident[:, None, :]).reshape(len(h), -1))
    return np.column_stack(cols)


@dataclass
class Profile:
    kind: str
    weights: np.ndarray
    prior: "Profile | None" = None

    def predict(self, p, d):
        p, d = np.broadcast_arrays(np.atleast_1d(p), np.atleast_1d(d))
        if self.kind == "nearest":
            distance = (p[:, None] - self.weights[:, 0]) ** 2 + 9 * (
                d[:, None] - self.weights[:, 1]
            ) ** 2
            levels = self.weights[distance.argmin(axis=1), 2:]
        else:
            levels = (basis(p, d, self.kind) @ self.weights).reshape(-1, len(H))
        if self.prior:
            levels = levels + decibels(self.prior.predict(p, d))
        return norm(10 ** (np.clip(levels, -60, 0) / 20) * (frequency(p[:, None]) * H < 15000))

    def play(self, pitch, dynamic, seconds=0.6):
        """Generate a fresh sustained note with vibrato, without test audio."""
        t = np.arange(round(seconds * RATE)) / RATE
        hz = frequency(pitch) * 2 ** (0.0025 * np.sin(2 * np.pi * 5 * t))
        phase = 2 * np.pi * np.cumsum(hz) / RATE
        env = (1 - np.exp(-t / 0.015)) * np.minimum(1, np.maximum(0, (seconds - t) / 0.065))
        return (
            env
            * (np.sin(phase[:, None] * H) @ self.predict(pitch, dynamic)[0])
            * 0.25
            * 10 ** (dynamic * 4 / 20)
        )


def fit(p, d, a, kind="smooth", prior=None):
    if kind not in KINDS or len(p) == 0:
        raise ValueError("Unknown model or no observations")
    p, d = np.asarray(p), np.asarray(d)
    levels = decibels(a)
    if prior:
        levels = levels - decibels(prior.predict(p, d))
    if kind == "nearest":
        return Profile(kind, np.column_stack([p, d, levels]), prior)
    x = basis(p, d, kind)
    valid = (frequency(p[:, None]) * H < 15000).ravel()
    x = x[valid]
    ridge = 3.0 if prior else 1.0
    w = solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ levels.ravel()[valid], assume_a="pos")
    return Profile(kind, w, prior)


def errors(p, truth, pred):
    valid = frequency(np.asarray(p)[:, None]) * H < 15000
    truth = norm(truth * valid)
    pred = norm(pred * valid)
    log_mae = (abs(decibels(pred) - decibels(truth)) * valid).sum(axis=1) / valid.sum(axis=1)
    return np.column_stack([log_mae, ((pred - truth) ** 2).sum(axis=1)])
