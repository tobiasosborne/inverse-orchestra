"""Estimate late decay before quiet gaps. This is a follow-up to the subband pilot."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

from experiments.adaptation import dump

from .layers import SEED, calibrate, capture
from .oboe import JAN, RATE, SONGS
from .room_decay import blind_decay, channel, probe_decay


def pauses(x):
    """Fit decays backwards from sustained near-floor passages and abstain if scarce."""
    step = RATE // 100
    power = np.mean(x[: len(x) // step * step].reshape(-1, step) ** 2, axis=1)
    if len(power) < 50:
        return []
    power = median_filter(power, 3, mode="nearest")
    floor = max(1e-14, np.quantile(power, 0.015))
    quiet = power < 2 * floor
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    above = 10 * np.log10(np.maximum(power / floor - 1, 1e-6))
    estimates = []
    for gap, end in edges.reshape(-1, 2):
        if end - gap < 10 or gap < 10:
            continue
        # Track the last 12 dB above the floor, avoiding the direct release.
        lo = max(0, gap - 80)
        high = np.flatnonzero(above[lo:gap] > 16)
        if not len(high):
            continue
        begin = lo + high[-1]
        low = np.flatnonzero(above[begin:gap] > 4)
        section = above[begin : begin + low[-1] + 1]
        if len(section) < 7:
            continue
        t = np.arange(len(section)) * 0.01
        slope, intercept = np.polyfit(t, section, 1)
        if slope >= 0 or np.std(section - intercept - slope * t) > 1.75:
            continue
        estimates.append(float(-60 / slope))
    return estimates


def main():
    report = []
    paths = sorted(
        p for p in SONGS.glob("*/tracks_normalized/01_ob.wav") if p.parents[1].name != JAN
    )
    if len(paths) != 9:
        raise ValueError("Expected nine evaluation songs")
    for j, seconds in enumerate((0.55, 1.2, 1.9)):
        h = channel(seconds, SEED + 100 + j)
        probe = calibrate(h)
        results = {}
        for i, path in enumerate(paths):
            x, r = sf.read(path)
            if r != RATE or x.ndim != 1:
                raise ValueError("Expected isolated mono performance")
            wet = capture(x, h, SEED + 120 + i)
            samples = pauses(wet)
            results[path.parents[1].name] = {
                "pauses": samples,
                "pause_s": float(np.median(samples)) if len(samples) >= 2 else None,
                "subband_s": blind_decay(wet)["seconds"],
            }
        row = {"target_s": seconds, "probe_s": probe_decay(probe.impulse), "songs": results}
        for method in ("pause_s", "subband_s"):
            estimates = [v[method] for v in results.values() if v[method] is not None]
            row[method] = float(np.median(estimates)) if estimates else None
            print(seconds, method, len(estimates), row[method], np.round(estimates, 3), flush=True)
        report.append(row)
    dump(Path("outputs/layers/pauses.json"), report)


if __name__ == "__main__":
    main()
