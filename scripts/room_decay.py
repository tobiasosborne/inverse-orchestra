"""Exploratory comparison of probe and music-only decay estimates on simulated channels."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, stft

from experiments.adaptation import dump

from .layers import SEED, calibrate, capture
from .oboe import JAN, RATE, SONGS


def channel(seconds, seed):
    """Known late envelope with a random field and deterministic early reflections."""
    t = np.arange(RATE * 2) / RATE
    rng = np.random.default_rng(seed)
    h = (t > 0.02) * rng.normal(size=len(t)) * 10 ** (-3 * t / seconds)
    h *= 0.68 / np.linalg.norm(h)
    h[0] = 1
    h[[125, 236, 521, 814]] = [0.51, -0.39, 0.28, 0.22]
    return lfilter([0.50], [1, -0.50], h)


def probe_decay(h):
    """Measure the first 15 dB of decay after the direct and early taps."""
    step = RATE // 100
    tail = h[2 * step :]
    power = (tail[: len(tail) // step * step].reshape(-1, step) ** 2).mean(axis=1)
    db = 10 * np.log10(np.maximum(power, 1e-18))
    end = next((k for k, y in enumerate(db) if y < db[0] - 15), len(db))
    if end < 5:
        return None
    slope = np.polyfit(np.arange(end) * 0.01, db[:end], 1)[0]
    return float(-60 / slope) if slope < 0 else None


def blind_decay(x):
    """Look for nearly straight decays with enough dynamic range in individual bands."""
    step = RATE // 100
    f, _, z = stft(x, RATE, nperseg=4 * step, noverlap=3 * step, boundary=None, padded=False)
    power = abs(z) ** 2
    bands = np.array(
        [power[(f >= low) & (f < 2 * low)].sum(axis=0) for low in (250, 500, 1000, 2000, 4000)]
    )
    db = 10 * np.log10(np.maximum(bands, 1e-18))
    # Limit the contribution of overlapping windows to one estimate per second.
    best = np.full(1 + db.shape[1] // 100, np.inf)
    for length in (8, 12, 19, 29, 43):
        if db.shape[1] < length:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(db, length, axis=1)
        time = np.arange(length) * 0.01
        time -= time.mean()
        slope = (windows @ time) / (time @ time)
        explained = slope**2 * (time @ time)
        total = np.sum((windows - windows.mean(axis=2, keepdims=True)) ** 2, axis=2)
        use = (slope * 0.01 * (length - 1) < -12) & (explained > 0.92 * total)
        _, starts = np.nonzero(use)
        np.minimum.at(best, starts // 100, -60 / slope[use])
    samples = best[np.isfinite(best)]
    return {"seconds": float(np.median(samples)) if len(samples) else None, "windows": len(samples)}


def main():
    report = []
    paths = sorted(
        p for p in SONGS.glob("*/tracks_normalized/01_ob.wav") if p.parents[1].name != JAN
    )
    if len(paths) != 9:
        raise ValueError("Expected nine evaluation songs")
    for j, seconds in enumerate((0.4, 0.9, 1.6)):
        h = channel(seconds, SEED + j)
        probe = calibrate(h)
        estimates = {}
        for i, path in enumerate(paths):
            x, r = sf.read(path)
            if r != RATE or x.ndim != 1:
                raise ValueError("Expected isolated mono performance")
            wet = capture(x, h, SEED + 10 + i)
            estimates[path.parents[1].name] = blind_decay(wet)
        values = [e["seconds"] for e in estimates.values() if e["seconds"] is not None]
        result = {
            "target_s": seconds,
            "probe_s": probe_decay(probe.impulse),
            "blind": estimates,
            "median_s": float(np.median(values)) if values else None,
        }
        print(seconds, result["probe_s"], result["median_s"], np.round(values, 3), flush=True)
        report.append(result)
    dump(Path("outputs/layers/decay.json"), report)


if __name__ == "__main__":
    main()
