"""Generate full trajectories with independently corrupted clocks and observations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logit

from experiments.conductor import Clock
from experiments.time_repair import repair

RATIOS = {
    "double": (2, 1),
    "half": (1, 2),
    "fast": (3, 2),
    "slow": (2, 3),
    "four": (4, 3),
    "three": (3, 4),
}
CLEAN = (
    "steady",
    "gradual",
    "reset",
    "fermata",
    "meter",
    "subdivide",
    "distractor",
    "pickup",
    "mislit",
    "deep_hold",
    "unmarked",
    "stair",
)
FAULTS = (
    *RATIOS,
    "extra",
    "skip",
    "conflict",
    "outage",
    "late",
    "audible",
    "phase",
    "buried",
    "speed_end",
    "speed_start",
    "pulse_extra",
    "pulse_skip",
    "both",
    "cancel",
)
METERS = ((4, 4), (3, 4), (2, 4), (6, 8), (3, 8), (2, 2), (3, 2))


@dataclass
class Case:
    good: Clock
    seed: Clock
    d: dict
    events: np.ndarray
    step: float
    start: int
    stop: int


def synth(kind, seed):
    """Sample a changing performance. Labels only score the resulting estimates."""
    rng = np.random.default_rng(seed)
    n, d = METERS[seed % len(METERS)]
    step = min(1.0, 4 / d)
    width = round(4 * n / d / step)
    pace = rng.uniform(0.36, 0.78)
    if d == 8 or d == 2:
        pace *= 0.65
    size = width * int(rng.integers(43, 70))
    start = (size // (3 * width)) * width + int(rng.integers(0, width))
    length = 24
    if kind in ("pulse_extra", "pulse_skip"):
        length = 1 if kind == "pulse_extra" else 2
    if kind == "speed_start":
        start = 0
    if kind == "speed_end":
        start = size - length
    if kind in ("extra", "skip", "fermata", "deep_hold"):
        length = width
        start -= start % width
    stop = start + length
    i = np.arange(size)
    dt = pace * np.exp(0.095 * np.sin(i / 15) + 0.04 * np.sin(i / 5) + rng.normal(0, 0.015, size))
    if kind == "gradual":
        dt *= np.exp(0.49 * np.sin(i / 21))
    if kind in ("reset", "unmarked"):
        dt[start:stop] *= rng.choice([0.5, 2 / 3, 1.5, 2])
    if kind == "mislit":
        dt[start:stop] *= 1.5
    if kind == "deep_hold":
        dt[start:stop] *= 2.1
    if kind == "stair":
        dt[start:] *= rng.choice([0.5, 2 / 3, 1.5, 2])
    if kind == "buried":
        dt *= np.exp(0.35 * np.sin(i / 15))
    if kind in ("extra", "skip", "fermata", "deep_hold"):
        dt[start:stop] *= rng.uniform(1.05, 1.6)
    if kind == "meter":
        start -= start % width
        alt = (2, 4) if n != 2 else (3, 4)
        num2 = int(rng.integers(16, 25))
        size = start + num2 * alt[0]
        dt = np.resize(dt, size)
        dt[start:] = rng.uniform(0.36, 0.60)
        meters = ((n, d),) * (start // width) + (alt,) * num2
        q = np.r_[np.arange(start) * step, start * step + np.arange(num2 * alt[0] + 1)]
        edges = np.r_[
            np.arange(0, start, width) * step, start * step + np.arange(num2 + 1) * alt[0]
        ]
        index = np.r_[np.arange(start) % width, np.arange(size - start) % alt[0]]
        pickup = 0.0
    else:
        q = np.arange(size + 1) * step
        index = np.arange(size) % width
        pickup = 0.0
        edges = np.arange(0, size + 1, width) * step
        if kind in ("pickup", "late", "audible", "phase"):
            pickup = step
            q = q[: -width + 1]
            dt = dt[: len(q) - 1]
            index = (np.arange(len(dt)) - 1) % width
            edges = np.r_[0, edges[:-1] + step]
            size = len(dt)
        meters = ((n, d),) * (len(edges) - 1)
    t = np.r_[0, np.cumsum(dt)] + rng.uniform(0.3, 2.0)
    good = Clock(t, q, edges, meters, pickup)
    shape = t + rng.normal(0, 0.012, len(t))
    clock = Clock(shape, q, edges, meters, pickup)
    if kind in ("late", "audible"):
        clock = Clock(shape[1:], q[1:] - step, edges[1:] - step, meters[1:])
    if kind == "phase":
        high = np.ceil(q[-1] / (width * step)) * width * step
        clock = Clock(
            np.r_[shape, shape[-1] + (high - q[-1]) * pace / step],
            np.r_[q, high],
            np.arange(0, high + 0.1, width * step),
            meters,
        )
    if kind in (
        *RATIOS,
        "extra",
        "skip",
        "conflict",
        "outage",
        "buried",
        "speed_end",
        "speed_start",
        "pulse_extra",
        "pulse_skip",
        "both",
        "cancel",
    ):
        old, new = RATIOS.get(kind, (3, 2))
        shift = round((old / new - 1) * length)
        if kind in ("extra", "skip", "pulse_extra", "pulse_skip"):
            shift = 1 if "extra" in kind else -1
        distorted = q + step * shift * np.clip((np.arange(len(q)) - start) / length, 0, 1)
        if kind == "cancel":
            a = np.arange(len(q)) - start
            distorted = q + step * 0.5 * np.minimum(
                np.clip(a, 0, length), np.clip(length - a, 0, length)
            )
        if kind == "both":
            later = min(size - 20, stop + 18)
            distorted -= step * 6 * np.clip((np.arange(len(q)) - later) / 12, 0, 1)
        bars = np.arange(int(np.ceil(distorted[-1] / (width * step))) + 1) * width * step
        if distorted[-1] < bars[-1]:
            shape = np.r_[shape, shape[-1] + (bars[-1] - distorted[-1]) * pace / step]
            distorted = np.r_[distorted, bars[-1]]
        clock = Clock(shape, distorted, bars, ((n, d),) * (len(bars) - 1))
    # Acoustic events mix held bass, repeated accompaniment, displaced melody
    # and incidental false attacks. The detector has its own gaps and jitter.
    attacks = []
    for j in range(size):
        if kind in ("extra", "skip", "fermata", "deep_hold") and start < j < stop:
            continue
        down = index[j] == 0
        duration = (
            t[stop] - t[j]
            if j == start and kind in ("extra", "skip", "fermata", "deep_hold")
            else dt[j]
        )
        if down or rng.random() < 0.30:
            attacks.append((t[j], duration * rng.uniform(0.6, 0.9), 36 + (j // width * 5) % 12, 0))
        if down or rng.random() < 0.42:
            attacks.append((t[j], duration * 0.8, 53 + (j // width * 7) % 12, 1))
        if not down and rng.random() < 0.17:
            continue
        div = rng.choice([1, 2, 3], p=[0.62, 0.31, 0.07])
        if kind == "subdivide" and start <= j < stop:
            div = 3
        if duration > dt[j] + 0.1:
            div = 1
        for offset in range(div):
            pitch = 64 + ((j * 5 + offset + seed) % 13)
            attacks.append((t[j] + dt[j] * offset / div, duration * 0.8 / div, pitch, 2))
    events = np.asarray(attacks, float)
    events[:, 0] += rng.normal(0, 0.020, len(events))
    events[:, 1] = events[:, 0] + np.maximum(0.04, events[:, 1] + rng.normal(0, 0.022, len(events)))
    events = events[rng.random(len(events)) > 0.06]
    if kind in ("audible", "phase"):
        events = np.vstack(([t[0], t[1] - 0.02, 58, 1], [t[0] + 0.01, t[1], 69, 2], events))
    total = round(50 * (t[-1] + 1))
    obs = np.full((2, total), 0.008)
    env = np.zeros(total)
    for a, b, _, _ in events:
        env[round(a * 50) : round(b * 50)] += 1

    def mark(k, at, value):
        pos = round(50 * (at + rng.normal(0, 0.026)))
        if 0 <= pos < total:
            obs[k, pos] = max(obs[k, pos], value)

    for j, dt0 in enumerate(dt):
        if kind in ("extra", "skip", "fermata", "deep_hold") and start < j < stop:
            continue
        if kind in ("outage", "distractor", "conflict", "mislit", "unmarked") and start <= j < stop:
            continue
        if rng.random() > 0.15:
            mark(0, t[j], rng.uniform(0.6, 0.98))
        if index[j] == 0 and rng.random() > 0.18:
            mark(1, t[j], rng.uniform(0.65, 0.97))
        if rng.random() < 0.12:
            mark(0, t[j] + dt0 * 0.5, rng.uniform(0.27, 0.75))
    if kind in ("distractor", "conflict", "mislit"):
        for j, at in enumerate(np.linspace(t[start], t[stop], 36, endpoint=False)):
            mark(0, at, 0.87)
            if j % width == 0:
                mark(1, at, 0.77)
    if kind == "phase":
        for j in np.flatnonzero(index == 0):
            obs[1, round(t[j] * 50)] = 0.99
    return Case(good, clock, {"beat": logit(obs), "env": env}, events, step, start, stop)


def score(job):
    kind, seed = job
    x = synth(kind, seed)
    t = x.good.times[:-1]
    result, r = repair(x.seed, x.events, x.d)

    def measure(c):
        within = abs(c.position(t) - x.good.quarters[:-1]) < 0.125 * x.step
        if kind == "phase" and c.pickup != x.good.pickup:
            return 0.0
        return np.mean(within)

    before, after = measure(x.seed), measure(result)
    return kind, seed, round(float(before), 4), round(float(after), 4), r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=14)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    args = p.parse_args()
    records = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for kind in (*CLEAN, *FAULTS):
            data = list(
                pool.map(score, [(kind, i) for i in range(args.start, args.start + args.count)])
            )
            _, _, before, after, report = zip(*data)
            records[kind] = data
            act = sum(bool(r["changed"]) for r in report)
            print(
                f"{kind:12} {act:3} edited, {np.mean(before):.3f} to {np.mean(after):.3f}, "
                f"{sum(x > 0.99 for x in after):3} near-exact",
                flush=True,
            )

    if args.out:
        with args.out.open("x") as f:
            json.dump(records, f, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
