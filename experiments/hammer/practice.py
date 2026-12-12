"""Compose short exercises without using a reference score. Control the level of masking."""

import numpy as np

from experiments.duet.concert import dry, room
from experiments.duet.players import RATE


def exercise(seed):
    rng = np.random.default_rng(seed)
    length = 18
    step = rng.uniform(0.39, 0.66)
    palette = (
        np.array([0, 2, 3, 5, 7, 9, 10]) if rng.random() < 0.5 else np.array([0, 2, 4, 5, 7, 9, 11])
    )
    center = int(rng.integers(55, 67))

    def pitch(degree):
        return int(center + palette[degree % 7] + 12 * (degree // 7))

    rows = []
    # Uneven grouping, silence, pedal and repeated notes. Each hand moves independently.
    for part in (1, 2):
        j = 0
        degree = int(rng.integers(-2, 6)) if part == 1 else int(rng.integers(-14, -8))
        change = rng.uniform(0.12, 0.52)
        chord = rng.uniform(0.08, 0.70) if part == 1 else rng.uniform(0.03, 0.35)
        offset = rng.uniform(-8, 8)
        while j < length:
            duration = rng.choice(
                [0.25, 0.5, 0.75, 1, 1.5],
                p=[0.12, 0.52, 0.06, 0.24, 0.06] if part == 1 else [0.03, 0.19, 0.08, 0.42, 0.28],
            )
            if rng.random() > change:
                degree += int(rng.choice([-5, -3, -2, -1, 1, 2, 3, 5]))
            degree = int(np.clip(degree, *((-2, 10) if part == 1 else (-16, -5))))
            intervals = [0]
            if rng.random() < chord:
                intervals.extend([2, 4] if rng.random() < 0.42 else [int(rng.choice([2, 3, 4]))])
            velocity = rng.uniform(41, 88) + offset
            if rng.random() > 0.13:
                for interval in intervals:
                    rows.append(
                        (
                            part,
                            j,
                            min(j + duration, length),
                            pitch(degree + interval),
                            int(velocity + rng.uniform(-5, 5)),
                        )
                    )
            j += duration
    # Some entrances coincide with piano notes, including deliberate same-pitch doublings.
    j = 0
    degree = 6
    piano = {}
    for part, a, b, p, v in rows:
        if part == 1:
            piano[a] = p
    while j < length:
        duration = rng.choice([0.25, 0.5, 0.75, 1, 1.5, 2], p=[0.12, 0.30, 0.10, 0.27, 0.15, 0.06])
        degree = int(np.clip(degree + rng.choice([-5, -3, -2, -1, 0, 1, 2, 3, 5]), 0, 15))
        p = piano[j] if j in piano and rng.random() < 0.33 else pitch(degree)
        if rng.random() > 0.12:
            rows.append((0, j, min(length, j + duration), p, int(rng.integers(48, 91))))
        j += duration
    return sorted(rows), float(step)


def session(bank, seed, violin):
    rows, step = exercise(seed)
    stems, trace = dry(bank, rows, step, seed=seed + 51000)
    rng = np.random.default_rng(seed + 82000)
    if violin is not None:
        score = [n for n in trace if n["part"] == 0]
        voice, _ = violin.play(score, stems.shape[1], seed=seed + 17000)
        stems[0] = voice * np.linalg.norm(stems[0]) / max(np.linalg.norm(voice), 1e-8)
    stems[0] *= 10 ** (rng.uniform(-8, 6) / 20)
    mono = room(stems, rng.uniform(0.42, 2.1), seed + 34000).mean(1)
    mono += np.std(mono) * 10 ** (rng.uniform(-55, -26) / 20) * rng.standard_normal(len(mono))
    mono = mono / max(1e-9, abs(mono).max())
    # Last notes can continue to ring beyond the scored onset range.
    end = round((max(n["start"] for n in trace) + 1.4) * RATE)
    truth = np.array(
        sorted([n["start"], n["start"] + n["hold"], n["pitch"], 0] for n in trace if n["part"])
    )
    return mono[:end], truth
