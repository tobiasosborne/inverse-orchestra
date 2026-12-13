"""Measure standalone CPU inference on a procedurally generated stable-meter passage."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from experiments.metre_rank import rank


def ensemble(minutes, lines=12):
    """Eight-quarter rhythmic patterns, gently changing speed and false accents."""
    rng = np.random.default_rng(328)
    count = int(minutes * 120 // 8) * 8
    phase = np.arange(count)
    dt = 0.5 + 0.04 * np.sin(phase / 17) + 0.02 * np.cos(phase / 49)
    seconds = np.r_[0, np.cumsum(dt)]
    size = int(np.ceil(seconds[-1] * 50)) + 1
    beat = np.full((2, size), -6.0)
    index = np.rint(seconds[:-1] * 50).astype(int)
    beat[0, index] = rng.normal(3.0, 0.8, count)
    beat[0, index[::17]] = -3
    beat[1, index[::4]] = 3.2
    beat[1, index[2::8]] = 1.2
    beat[1, index[::52]] = -4
    events = []
    for k in range(lines):
        pattern = rng.choice([0.5, 1.0, 2.0], p=[0.55, 0.3, 0.15])
        start = np.arange(0, count, pattern)
        on = np.interp(start, np.arange(len(seconds)), seconds)
        pitch = 38 + (k * 7) % 29 + np.rint(6 * np.sin(start * np.pi / 4))
        on = np.maximum(0, on + rng.normal(0, 0.018, len(on)))
        off = on + 0.48 * pattern * rng.uniform(0.55, 1.05, len(on))
        active = rng.random(len(on)) > 0.10
        events.append(np.column_stack([on, off, pitch, np.full(len(on), k)])[active])
    return {"beat": beat}, np.vstack(events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--minutes", type=int, default=10)
    parser.add_argument("--lines", type=int, default=12)
    args = parser.parse_args()
    d, notes = ensemble(args.minutes, args.lines)
    start = time.perf_counter()
    results = rank(d, notes, model=args.model)
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
                "audio_seconds": d["beat"].shape[1] / 50,
                "attacks": len(notes),
                "seconds": elapsed,
                "peak_mib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "readings": len(results),
                "meter": results[0].clock.meters[0],
                "bars": len(results[0].clock.meters),
            }
        )
    )


if __name__ == "__main__":
    main()
