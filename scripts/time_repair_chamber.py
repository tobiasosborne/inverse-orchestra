"""Known clock corruptions on anonymous chamber emissions. No MIDI or grades."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.time_repair import repair
from scripts.metre_rank_data import OUT, catalog, listen


def corrupt(clock, factor):
    # Choose the middle third. Keep both ends on complete measures so that
    # a post-defect recovery cannot rely on the final bar phase.
    n = len(clock.meters)
    step = 3 if factor in (2 / 3, 4 / 3) else 2
    length = max(step, (n // (3 * step)) * step)
    start = (n - length) // 2
    a, b = clock.bars[[start, start + length]]
    old = np.unique(np.r_[clock.quarters, a, b])
    q = old + (factor - 1) * np.clip(old - a, 0, b - a)
    count = n + round((factor - 1) * length)
    bars = np.arange(count + 1) * clock.bars[1]
    q[-1] = bars[-1]
    return Clock(clock.time(old), q, bars, (clock.meters[0],) * count)


def resampled(clock, rate, rng):
    """Distort an arbitrarily positioned interval and jitter the resulting knots."""
    n, d = clock.meters[0]
    unit = min(1.0, 4 / d)
    width = round(4 * n / d / unit)
    size = round(clock.quarters[-1] / unit)
    length = min(int(rng.choice([6, 12, 18, 24])), 6 * max(1, size // 18))
    left = int(rng.integers(3, size - length - 1))
    pos = np.arange(size + 1)
    warped = pos + (rate - 1) * np.clip(pos - left, 0, length)
    count = int(np.ceil(warped[-1] / width))
    q = np.arange(round(warped[-1]) + 1)
    t = np.interp(q, warped, clock.time(unit * pos))
    shift = rng.normal(0, 0.01, len(t))
    limit = np.min(np.diff(t)) * 0.4
    t += np.clip(shift, -limit, limit)
    if q[-1] < count * width:
        t = np.r_[t, t[-1] + (count * width - q[-1]) * np.median(np.diff(t))]
        q = np.r_[q, count * width]
    return Clock(t, q * unit, np.arange(count + 1) * width * unit, (clock.meters[0],) * count)


def one(item):
    trial, key, source, randomized = item
    d, notes, _ = listen(key, source)
    doc = json.loads((OUT / "final" / "predictions" / key / "report.json").read_bytes())
    original = Clock.from_dict(doc["ranked"][0]["clock"])
    if original.pickup or len(set(original.meters)) != 1 or len(original.meters) < 6:
        raise ValueError("Expected complete stable-meter development clock")
    t = np.array([a.start for a in notes])
    truth = original.position(t)
    rng = np.random.default_rng([124, trial])
    conditions = {}
    for rate in (1, 1.5, 2 / 3, 2, 0.5):
        cases = []
        for _ in range(3 if randomized and rate != 1 else 1):
            if rate == 1:
                clock = original
            elif randomized:
                clock = resampled(original, rate, rng)
            else:
                clock = corrupt(original, rate)
            fixed, report = repair(clock, notes, d)
            cases.append(
                {
                    "input": float(np.mean(abs(clock.position(t) - truth) < 0.125)),
                    "output": float(np.mean(abs(fixed.position(t) - truth) < 0.125)),
                    "report": report,
                }
            )
        conditions[str(rate)] = cases
    return key, conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(i, k, v, args.randomized) for i, (k, v) in enumerate(catalog().items())]
        trials = dict(pool.map(one, jobs))
    with args.out.open("x") as f:
        json.dump(trials, f, allow_nan=False)
    for kind in next(iter(trials.values())):
        records = [case for item in trials.values() for case in item[kind]]
        active = sum(r["report"]["changed"] for r in records)
        print(
            f"{kind:8} {active:3} edited, "
            f"{np.mean([r['input'] for r in records]):.3f} to "
            f"{np.mean([r['output'] for r in records]):.3f}",
            sum(r["output"] > 0.99 for r in records),
        )


if __name__ == "__main__":
    main()
