"""Propose a new attack from other recordings, only where local proposals are absent."""

from collections import defaultdict

import numpy as np
from scipy.fft import rfft

from experiments.performances.warp import RATE
from orchestra.parts import NTRAIN, PARTS

GAP = 0.100
SHIFT = 5.0
BUDGETS = (0.01, 0.03, 0.05, 0.10)
PRIMARY = 0.03
METHODS = ("peer", "acoustic", "combined", "wrong_local", "shift")


def harmonics(y):
    """Harmonic contrast relative to surrounding bins, in 10 ms steps."""
    n = 1440
    hop = RATE // 100
    window = np.hanning(n).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, n // 2), n)[::hop]
    h = np.arange(1, 9)
    f = 440 * 2 ** ((np.arange(128) - 69) / 12)
    at = f[:, None] * h
    # ±0.9 semitone or two flank bins outside the Hann main lobe.
    width = np.maximum(17, at * 0.054)
    grid = np.stack((at, at - width, at + width))
    ix = np.rint(grid * 4096 / RATE).astype(int).clip(0, 2048)
    weight = (at < 5400) / np.sqrt(h)
    result = []
    for i in range(0, len(frames), 128):
        spec = np.abs(rfft(frames[i : i + 128] * window, 4096, workers=1))
        level = np.linalg.norm(spec, axis=1, keepdims=True)
        a, b, c = np.moveaxis((spec / np.maximum(level, 1e-6))[:, ix], 1, 0)
        result.append((np.maximum(a - 0.5 * (b + c), 0) * weight).sum(axis=2))
    return np.vstack(result)


def support(table, time, pitch):
    center = round(time * 100)
    idx = (center + np.arange(-12, 14)).clip(0, len(table) - 1)
    x = table[idx, pitch]
    after = x[15:].mean()
    before = x[:9].mean()
    # Nearby pitches and subharmonics can also explain these peaks.
    alternatives = np.clip([pitch - 1, pitch + 1, pitch - 12], 0, 127)
    rival = table[idx[15:]][:, alternatives].mean(axis=0).max()
    return float(after + 1.4 * (after - before) - 0.25 * rival)


def project(meta, companions, target, duration, *, displace=False):
    """Single proposals in the partners are independent of this target's classifier.

    Group by physical pitch and time before choosing a section. Each source row
    can support only one new attack. One recording has only one vote per cluster.
    """
    local = defaultdict(list)
    for t, _, pitch in meta[:, :3]:
        local[int(pitch)].append(t)

    def missing(t, p):
        return all(abs(t - v) > GAP + 1e-8 for v in local[p])

    projected = defaultdict(list)
    for identity, (rows, path) in enumerate(companions):
        if not path.accepted:
            continue
        sources = defaultdict(list)
        for v in rows:
            if 0 <= v[3] < NTRAIN:
                sources[int(v[4])].append(v)
        inverse = path.reversed()
        for events in sources.values():
            a, b, p = events[0][:3]
            pitch = int(p) + path.transpose_right
            times, weights = inverse.coordinates(np.array([a, b]))
            onset = float(times[0])
            trust = float(weights[0])
            if trust < 0.20 or not 0 <= pitch <= 127:
                continue
            if displace:
                onset = (onset + SHIFT) % duration
            if onset < 0 or onset >= duration or not missing(onset, pitch):
                continue
            scores = np.zeros(NTRAIN)
            for _, _, _, k, _, strength in events:
                k = int(k)
                if PARTS[k].low <= pitch <= PARTS[k].high:
                    scores[k] = strength * trust
            if scores.max() > 0:
                projected[pitch].append((onset, identity, scores, max(0.06, times[1] - times[0])))
    result = []
    for pitch, rows in sorted(projected.items()):
        remaining = sorted(rows, key=lambda x: (-x[2].max(), x[0], x[1]))
        recent = []
        while remaining:
            pivot = remaining[0][0]
            group = {}
            unused = []
            for row in remaining:
                if abs(row[0] - pivot) <= 0.085:
                    group.setdefault(row[1], row)
                else:
                    unused.append(row)
            remaining = unused
            ordered = list(group.values())
            votes = np.stack([r[2] for r in ordered])
            sums = votes.sum(0)
            part = int(sums.argmax())
            onset = float(np.average([r[0] for r in ordered], weights=votes.max(1)))
            if not missing(onset, pitch):
                continue
            if any(abs(onset - t) < 0.067 for t in recent):
                continue
            recent.append(onset)
            end = min(duration, onset + np.median([r[3] for r in ordered]))
            here = support(target, onset, pitch)
            shifted = support(target, (onset + SHIFT) % duration, pitch)
            count = int(sum(votes[:, part] > 0))
            strength = float(sums[part] + 0.15 * (count - 1))
            result.append((onset, end, pitch, part, count, strength, here, shifted, len(ordered)))
    return np.array(sorted(result), float).reshape(-1, 9)


def order(rows, mode):
    if mode == "peer":
        value = rows[:, 5]
    elif mode == "acoustic":
        value = rows[:, 6]
    elif mode in ("combined", "wrong_local", "shift"):
        local = rows[:, 7 if mode == "wrong_local" else 6]
        value = np.log(rows[:, 5] + 0.05) + 3.0 * local
    else:
        raise ValueError("Unknown ranking")
    return np.argsort(-value, kind="stable")


def select(real, sham, size, rate=PRIMARY):
    """Match intervention counts within each take, including zero support."""
    n = min(round(size * rate), len(real), len(sham))
    return {k: x[order(x, k)[:n]] for k in METHODS for x in [sham if k == "shift" else real]}
