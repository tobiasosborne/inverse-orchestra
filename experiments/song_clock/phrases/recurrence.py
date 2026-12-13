"""Soft pulse-count constraints from returns within a single performance."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..evidence import FPS


@dataclass(frozen=True)
class Return:
    first: int
    stop: int
    other: int
    end: int
    similarity: float
    weight: float
    kind: str = "harmony"
    endpoints: tuple = ()


def profiles(e):
    n = len(e.beat)
    on, off, pitch, solo, _velocity, confidence = e.rows.T
    i, j = e.frame(on), e.frame(off)
    pc = np.rint(pitch).astype(int) % 12
    low = np.quantile(pitch, 0.30)
    strength = np.clip((off - on) / 0.42, 0.12, 1.0) * np.sqrt(confidence)
    signals = []
    for role in (1 - solo, (1 - solo) * np.exp(-np.maximum(0, pitch - low) / 7), solo):
        change = np.zeros((n, 12))
        np.add.at(change, (i, pc), role * strength)
        attack = change.copy()
        np.add.at(change, (j, pc), -role * strength)
        h = gaussian_filter1d(np.maximum(0, change.cumsum(0)) + 8 * attack, 4.0, axis=0)
        signals.append(h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 0.40))
    return np.stack(signals, axis=1)


def matching(e, a):
    # Compare normalized acoustic shape over one to three consecutive
    # gaps. Keep the candidate's internal pulse count out of matching.
    candidates = [
        (i, i + k)
        for k in (1, 2, 3)
        for i in range(len(a.frames) - k)
        if 1.65 <= (a.frames[i + k] - a.frames[i]) / FPS <= 13.0
    ]
    if len(candidates) < 2:
        return []
    start, end = np.array(candidates).T
    t = a.frames[start]
    u = a.frames[end]
    duration = u - t
    samples = np.linspace(-0.08, 1.08, 30)
    pos = t[:, None] + duration[:, None] * samples
    positions = np.rint(pos).astype(int).clip(0, len(e.beat) - 1)
    raw = profiles(e)[positions]
    # Remove most of the sustained background. One static sonority gives
    # little evidence about how many pulses a passage should contain.
    motion = raw - raw.mean(axis=1, keepdims=True)
    dynamic = np.mean(motion**2, axis=(1, 2, 3))
    voiced = raw[:, :, 2].sum((1, 2)) > 3
    vectors = motion + 0.22 * raw
    flat = vectors.reshape(len(t), -1)
    norm = np.linalg.norm(flat, axis=1, keepdims=True)
    x = flat / np.maximum(norm, 1e-8)
    sim = x @ x.T
    for shift in range(1, 12):
        other = np.roll(vectors, shift, axis=-1).reshape(len(t), -1)
        sim = np.maximum(sim, x @ (other / np.maximum(norm, 1e-8)).T - 0.055)
    distance = np.maximum(t[:, None] - u, t - u[:, None])
    comparable = abs(np.log(duration[:, None] / duration)) < np.log(1.75)
    good = (
        (distance > 2.0 * FPS)
        & comparable
        & (voiced[:, None] == voiced)
        & (dynamic[:, None] > 0.011)
        & (dynamic > 0.011)
    )
    sim = np.where(good, sim, -np.inf)
    strongest = sim.argmax(1)
    pairs = []
    for i, j in enumerate(strongest):
        if i >= j or strongest[j] != i or sim[i, j] < 0.62:
            continue
        quality = float(sim[i, j])
        weight = np.clip((quality - 0.60) / 0.25, 0.04, 1.0)
        earlier, later = sorted((candidates[i], candidates[j]))
        pairs.append(Return(*earlier, *later, quality, float(weight)))
    # Nearby hits on exactly the same material are correlated.
    accepted = []
    for pair in sorted(pairs, key=lambda p: -p.similarity):
        if any(abs(pair.first - p.first) <= 1 and abs(pair.other - p.other) <= 1 for p in accepted):
            continue
        accepted.append(pair)
    return accepted


def melody(e, a):
    """Match sung interval contours independently of orchestral texture."""
    t, b, p, voice, _, conf = e.rows.T
    keep = (voice > 0) & (b - t >= 0.18) & (conf >= 0.45)
    t = t[keep] * FPS
    p = p[keep]
    proposed = []
    for length in (7, 5):
        if len(t) < length * 2:
            continue
        pos = np.lib.stride_tricks.sliding_window_view(t, length)
        pitches = np.lib.stride_tricks.sliding_window_view(p, length)
        intervals = np.diff(pos, axis=1)
        shape = np.log(np.maximum(1, intervals))
        shape -= np.median(shape, axis=1)[:, None]
        contour = pitches - pitches[:, 0, None]
        usable = (np.ptp(pitches, axis=1) >= 3) & (intervals.max(1) < 4.5 * FPS)
        for i in np.flatnonzero(usable):
            distance = np.abs(contour - contour[i])
            same = usable & (pos[:, 0] > pos[i, -1] + FPS) & (np.mean(distance <= 1, axis=1) >= 0.8)
            if not np.any(same):
                continue
            rhythm = np.exp(-0.5 * ((shape - shape[i]) / 0.34) ** 2).mean(1)
            pitch = np.exp(-0.5 * (distance / 1.1) ** 2).mean(1)
            agreement = np.where(same, 0.65 * pitch + 0.35 * rhythm, 0)
            j = agreement.argmax()
            quality = agreement[j]
            if quality < (0.84 if length == 7 else 0.89):
                continue
            # Keep the singer's true acoustic positions. The solver compares
            # fractional beats at these endpoints under *each* candidate map.
            ends = pos[[i, j]][:, [0, -1]].ravel()
            if ends[0] < a.frames[0] - 5 or ends[-1] > a.frames[-1] + 5:
                continue
            ids = np.searchsorted(a.frames, ends, side="left")
            ids[::2] = np.searchsorted(a.frames, ends[::2], side="right") - 1
            ids = ids.clip(0, len(a.frames) - 1)
            if not ids[0] < ids[1] <= ids[2] < ids[3]:
                continue
            weight = (0.90 if length == 7 else 0.6) * np.clip((quality - 0.75) / 0.22, 0, 1)
            proposed.append(
                Return(
                    *map(int, ids), float(quality), float(weight), "melody", tuple(map(float, ends))
                )
            )
    return proposed


def _screen(a, match, attacks):
    """Distinguish a changed written rhythm from a changed performance tempo."""
    r = match
    endpoints = r.endpoints or a.frames[[r.first, r.stop, r.other, r.end]]
    times = np.asarray(endpoints).reshape(2, 2)
    rough = np.interp(times, a.raw, np.arange(len(a.raw)))
    beats = np.diff(rough, axis=1).ravel()
    onsets = np.diff(np.searchsorted(attacks, times - 5), axis=1).ravel()
    lo, hi = np.argsort(beats)
    ratio = (beats[hi] + 0.5) / (beats[lo] + 0.5)
    if beats[hi] - beats[lo] <= 1.3 or ratio < 1.32:
        return True
    # More played notes *and* more pulses in one occurrence suggest
    # augmentation. For a large discrepancy demand accompanying motion
    # in both occurrences with a comparable number of distinct attacks.
    if min(onsets) < 2:
        return False
    return bool((onsets[hi] + 0.5) / (onsets[lo] + 0.5) < 1.25)


def correspondences(e, a, *, screen=True, rejected=None):
    matches = matching(e, a)
    # A thin instrumental texture can produce many near-duplicate matches.
    # Require additional shape similarity for pairs with sparse vocal evidence.
    voice = e.rows[e.rows[:, 3] > 0, 0] * FPS
    pairs = []
    for match in matches:
        sounding = np.searchsorted(
            voice, a.frames[[match.first, match.stop, match.other, match.end]]
        )
        active = np.diff(sounding)[::2]
        if active.min() < 2 and match.similarity < 0.88:
            continue
        pairs.append(match)
    pairs.extend(melody(e, a))
    level = e.onset + 0.40 * e.bass + 0.5 * e.harmony
    attacks = find_peaks(level, distance=11, height=0.25)[0]
    selected = []
    for pair in sorted(pairs, key=lambda p: -p.weight):
        if screen and not _screen(a, pair, attacks):
            if rejected is not None:
                rejected.append(pair)
            continue
        if any(abs(pair.first - p.first) <= 1 and abs(pair.other - p.other) <= 1 for p in selected):
            continue
        selected.append(pair)
    return selected


def accent_transfer(heavy, counts, relations, frames):
    """Pass weak accent evidence between homologous pulse positions."""
    loc = np.r_[0, np.cumsum(counts)]
    value = heavy.copy()
    weight = np.ones(len(heavy))
    for r in relations:
        if r.endpoints:
            start, end, again, last = np.interp(r.endpoints, frames, np.arange(len(frames)))
            if abs(end - start - last + again) > 0.35:
                continue
            lag = again - start
            if abs(round(lag) - lag) > 0.24:
                continue
            first = np.arange(int(np.ceil(start)), int(np.floor(end)) + 1)
            other = first + round(lag)
            if len(other) and other[-1] >= len(frames):
                continue
        else:
            first = np.arange(loc[r.first], loc[r.stop] + 1)
            other = np.arange(loc[r.other], loc[r.end] + 1)
        if len(first) != len(other):
            continue
        alpha = 0.65 * r.weight
        for to, source in ((first, other), (other, first)):
            value[to] += alpha * heavy[source]
            weight[to] += alpha
    return value / weight
