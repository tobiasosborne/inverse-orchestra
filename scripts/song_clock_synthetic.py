"""Procedural sung phrases against orchestral harmony with known performed clocks."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.special import logit

from experiments.conductor import Clock

SCENARIOS = (
    "steady",
    "rubato",
    "changing",
    "fermata",
    "reset",
    "pickup",
    "sparse",
    "misleading",
    "instrumental",
    "displaced",
    "masked",
    "compound",
)


@dataclass(frozen=True)
class Case:
    clock: Clock
    d: dict
    attacks: np.ndarray
    sung: np.ndarray


def synth(scenario, seed, bars=28):
    """Acoustic mockup. No lyrics or source recording are needed."""
    rng = np.random.default_rng(seed)
    changing = scenario not in ("steady", "rubato")
    count = np.full(bars, 3 + seed % 2)
    if changing:
        shape = np.array([4, 3, 2, 4, 5, 3])
        length = np.array([6, 4, 2, 5, 1, 6])
        count = np.resize(np.repeat(np.roll(shape, seed % len(shape)), length), bars)
    if scenario == "compound":
        count = np.resize(np.repeat([2, 3, 4, 2], [8, 6, 6, 8]), bars)
    edges = np.r_[0, np.cumsum(count)]
    n = edges[-1]
    pickup = scenario == "pickup"
    if pickup:
        n += 1
        edges = np.r_[0, edges + 1]
        count = np.r_[count[0], count]
    width = n
    first = 1 if pickup else 0
    q = np.arange(n + 1, dtype=float)
    start = 0.5 + rng.uniform(0.25, 1.5)
    dt = rng.uniform(0.73, 1.19) * np.ones(n)
    if scenario != "steady":
        dt *= np.exp(
            0.16 * np.sin(q[:-1] / 8) + 0.075 * np.cos(q[:-1] / 2.8) + rng.normal(0, 0.035, n)
        )
    if scenario == "reset":
        dt[n // 3 : n * 2 // 3] *= 0.62
    pauses = set()
    if scenario in ("fermata", "sparse"):
        for j in range(5, len(edges) - 1, 7):
            dt[edges[j] - 1] *= rng.uniform(1.7, 2.4)
            pauses.add(int(edges[j]))
    times = np.r_[0.0, np.cumsum(dt)] + start
    clock = Clock(times, q, edges.astype(float), tuple((int(a), 4) for a in count), float(first))
    duration = times[-1] + 0.5
    noise = 0.015 if scenario == "steady" else 0.040
    notes = []
    sung = []

    def note(position, span, pitch, solo, velocity, duty, delay=0.0, conf=0.87):
        t, stop = clock.time([position, min(n, position + span)])
        on = t + rng.normal(delay, noise * 1.35 if solo else noise)
        off = max(on + 0.06, t + duty * (stop - t) + rng.normal(0, noise))
        notes.append((on, off, pitch, float(solo), velocity, conf))
        if solo:
            sung.append((position, on))

    for j, (a, b) in enumerate(itertools.pairwise(edges)):
        chord = 38 + (5 * j + seed) % 12
        if not (scenario == "sparse" and j % 5 == 1):
            # Bass note and held chord. Some phrases begin without a bass.
            for k, interval in enumerate((0, 12, 16, 19)):
                if rng.random() < (0.30 if k else 0.09):
                    continue
                entry = 0.5 if scenario == "displaced" and j and j % 3 != 0 else 0
                note(
                    a + entry,
                    b - a - entry,
                    chord + interval,
                    False,
                    86 - k * 3,
                    rng.uniform(0.80, 1.02),
                )
        for beat in np.arange(a + 1, b):
            if (b - a >= 4 and beat == a + 2) or rng.random() < 0.30:
                for p in (chord + 7, chord + 14):
                    note(beat, min(2, b - beat), p, False, 70, rng.uniform(0.78, 0.97))
        if scenario == "sparse" and j % 3 != 0:
            continue
        div = 3 if scenario == "compound" else (2 if j % 7 in (3, 4) else 1)
        for position in np.arange(a, b, 1 / div):
            if rng.random() > (0.95 if scenario == "compound" else 0.60):
                continue
            pitch = chord + 12 + int(rng.choice([0, 4, 7, 9, 12]))
            note(
                position,
                1 / div,
                pitch,
                False,
                75 if position == a else 63,
                rng.uniform(0.54, 0.94),
            )
    if scenario != "instrumental":
        pos = 0.0
        while pos < n:
            length = float(rng.choice([0.5, 1, 1.5, 2, 3], p=[0.31, 0.33, 0.13, 0.14, 0.09]))
            limit = next((x for x in sorted(pauses) if x > pos), n)
            length = min(length, limit - pos)
            note(
                pos,
                length,
                59 + int(rng.choice([0, 2, 4, 5, 7, 9])),
                True,
                78,
                0.97,
                0.09 * np.sin(pos * 0.35),
                rng.uniform(0.52, 0.98),
            )
            pos += length
            if rng.random() < 0.08:
                pos += rng.choice([0.5, 1.0, 2.0, 4.0, 8.0])
    # False attacks and missing detections.
    events = np.asarray(notes)
    events = events[(events[:, 3] > 0) | (rng.random(len(events)) > 0.10)]
    for _ in range(round(len(events) * 0.09)):
        at = rng.uniform(times[0], times[-1] - 0.25)
        events = np.vstack(
            (events, [at, at + rng.uniform(0.08, 0.30), rng.integers(40, 84), 0, 61, 0.38])
        )
    if scenario == "masked":
        events = events[(events[:, 3] == 0) | (rng.random(len(events)) > 0.55)]
    events = events[events[:, 0].argsort()]
    total = round(duration * 50)
    env = np.zeros(total)
    for a, b, p, v, vel, c in events:
        env[round(a * 50) : round(b * 50)] += vel / 100
    env = np.sqrt(env) + rng.uniform(0, 0.05, total)
    raw = np.full((2, total), 0.03)
    low = scenario in ("sparse", "misleading", "instrumental", "displaced", "masked", "compound")

    def peak(channel, t, p):
        i = round((t + rng.normal(0, noise)) * 50)
        if 0 <= i < total:
            raw[channel, i] = max(raw[channel, i], p)

    for j in range(n):
        if scenario == "misleading" and n * 0.35 < j < n * 0.65:
            peak(0, times[j], 0.85)
            peak(0, clock.time(j + 0.5), 0.85)
            if j % 2 == 0:
                peak(1, times[j], 0.68)
        else:
            if rng.random() > (0.55 if low else 0.18):
                peak(0, times[j], rng.uniform(0.38, 0.99))
            if j in edges[first:] and rng.random() > (0.38 if low else 0.13):
                peak(1, times[j], rng.uniform(0.55, 0.99))
            elif rng.random() < (0.20 if low else 0.07):
                peak(1, times[j], rng.uniform(0.34, 0.74))
    for channel in (0, 1):
        for _ in range(int(0.40 * width)):
            peak(channel, rng.uniform(0, duration), rng.uniform(0.1, 0.45))
    sung = np.asarray(sung).reshape(-1, 2)
    if scenario == "compound":
        clock = Clock(times, 1.5 * q, 1.5 * clock.bars, tuple((int(3 * a), 8) for a in count))
        sung[:, 0] *= 1.5
    return Case(clock, {"beat": logit(raw), "env": env}, events, sung)
