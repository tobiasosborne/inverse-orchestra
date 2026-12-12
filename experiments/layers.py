"""Counterfactual note tests for one isolated wind instrument. No score input."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from .oboe import RATE, H, frequency
from .recording import separate

PITCHES = np.arange(58, 93)
STEP = 441
WIDTH = 2048
NFFT = 8192
TUNING = frequency(PITCHES[:, None] + np.arange(-0.4, 0.41, 0.10))
BINS = np.rint(TUNING[:, :, None] * H * NFFT / RATE).astype(int)
SAFE = np.minimum(BINS, NFFT // 2)
LAGS = np.rint(RATE / TUNING).astype(int)
METHODS = ("detector", "instrument", "player", "room", "guarded")


@dataclass(frozen=True)
class Room:
    """Mono response estimated from an independent dry/wet calibration probe."""

    impulse: np.ndarray

    @classmethod
    def estimate(cls, probe, capture):
        if len(probe) != len(capture) or len(probe) < RATE or not np.any(probe):
            raise ValueError("Expected matched probe and capture of at least one second")
        a = rfft(probe)
        b = rfft(capture)
        power = abs(a) ** 2
        response = irfft(b * a.conj() / (power + 0.001 * power.mean()), len(probe))
        return cls(response[: round(0.35 * RATE)].copy())

    def compensate(self, y):
        # A regularized inverse retains weak frequency bands without blowing
        # up nulls. Handle borders with guard samples on both sides.
        guard = len(self.impulse)
        n = next_fast_len(len(y) + 2 * guard)
        h = rfft(self.impulse, n)
        power = abs(h) ** 2
        inv = h.conj() / (power + 0.08 * max(1e-12, power.mean()))
        return irfft(rfft(np.pad(y, guard), n) * inv, n)[guard : guard + len(y)]


def evidence(x, instrument, player):
    """Compare every possible synthesized pitch at nine tuning offsets.

    After projecting onto the observed phases, the dot product with a unit
    amplitude profile is the optimal nonnegative gain. Its square is the
    explained energy in this sinusoidal approximation. No timbre fit here.
    """
    profiles = [m.predict(PITCHES, 0) for m in (instrument, player)]
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, WIDTH // 2), WIDTH)[::STEP]
    rows = []
    for block in np.array_split(frames, 1 + len(frames) // 64):
        window = block * np.hanning(WIDTH)
        spectrum = abs(rfft(window, NFFT))
        amp = spectrum[:, SAFE] * (BINS < NFFT // 2)
        salience = np.sum(np.sqrt(amp[:, :, :, :10]) / H[:10] ** 0.32, axis=3).max(axis=2)
        fits = [np.einsum("ntqh,th->ntq", amp, model).max(axis=2) ** 2 for model in profiles]
        # Independent check on repeating waveform shape, without a profile.
        ac = irfft(spectrum**2, NFFT)
        periodicity = ac[:, LAGS].max(axis=2) / np.maximum(ac[:, :1], 1e-16)
        rows.append(np.stack([salience, *fits, periodicity]))
    return np.concatenate(rows, axis=1)


def review(detector, instrument, player, room, periodicity, active):
    """Keep the original hypothesis if a layer cannot corroborate the edit."""
    old = detector.argmax(axis=1)
    proposed = room.argmax(axis=1)
    i = np.arange(len(old))
    neighbors = np.lib.stride_tricks.sliding_window_view(
        np.pad(np.where(active, proposed, -1), 2, constant_values=-1), 5
    )
    # The renderers share a prior and audio. Never count them as independent votes.
    checks = {
        "dry_support": (instrument.argmax(axis=1) == proposed)
        | (player.argmax(axis=1) == proposed),
        "detector_support": detector[i, proposed] >= 0.70 * detector[i, old],
        "periodic": periodicity[i, proposed] >= np.maximum(0.35, periodicity[i, old] - 0.08),
        "sustained": (neighbors == proposed[:, None]).sum(axis=1) >= 3,
        "margin": room[i, proposed] > 1.08 * room[i, old],
    }
    disputed = active & (old != proposed)
    change = disputed & np.logical_and.reduce(list(checks.values()))
    audit = [
        {
            "frame": int(j),
            "before": int(PITCHES[old[j]]),
            "proposal": int(PITCHES[proposed[j]]),
            "vetoes": [key for key, ok in checks.items() if not ok[j]],
        }
        for j in i[disputed]
    ]
    return np.where(change, proposed, old), audit


def notes(track, level, seconds):
    """Require a 3/5 frame majority, split a repeated pitch at a deep amplitude dip."""
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(track, 2), 5)
    ordered = np.sort(windows, axis=1)
    stable = np.where((windows == ordered[:, 2, None]).sum(axis=1) >= 3, ordered[:, 2], 0)
    boundaries = np.r_[0, np.flatnonzero(np.diff(stable)) + 1, len(stable)]
    events = []
    for a, b in itertools.pairwise(boundaries):
        if not stable[a] or b - a < 6:
            continue
        start = a
        for k in range(a + 7, b - 6):
            if k - start < 7 or level[k] >= 0.35 * min(
                max(level[k - 6 : k]), max(level[k + 1 : k + 7])
            ):
                continue
            if level[k] == min(level[k - 4 : k + 5]):
                events.append((start * 0.01, k * 0.01, int(stable[a])))
                start = k
        events.append((start * 0.01, min(seconds, b * 0.01), int(stable[a])))
    return events


def propose(audio, instrument, player, rooms):
    """Shared timing and activity budget across layers and room assumptions."""
    source = separate(audio, RATE)
    x = source.performance
    detector, base, personal, period = evidence(x, instrument, player)
    view = np.lib.stride_tricks.sliding_window_view(np.pad(x, STEP), 2 * STEP)[::STEP]
    level = np.sqrt(np.mean(view**2, axis=1))
    low, peak = np.quantile(level, [0.10, 0.95])
    active = level > max(0.025 * peak, min(3 * low, 0.12 * peak))
    results = {}
    for name, response in rooms.items():
        room = (
            personal
            if response is None
            else evidence(response.compensate(x), instrument, player)[2]
        )
        guarded, audit = review(detector, base, personal, room, period, active)
        tracks = [d.argmax(axis=1) for d in (detector, base, personal, room)] + [guarded]
        decisions = {
            k: notes(np.where(active, PITCHES[t], 0), level, len(x) / RATE)
            for k, t in zip(METHODS, tracks, strict=True)
        }
        results[name] = {"notes": decisions, "review": audit}
    return results
