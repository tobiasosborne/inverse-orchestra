"""Competing physical rates, bar lengths, printed units and opening rests."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks

from experiments.conductor import Clock
from experiments.conductor.acoustics import evidence
from experiments.conductor.clock import beat_size

from .phrases import contours, motifs, recurrence, rows
from .pulse import FPS, Pulse, observations, paths

METERS = ((2, 4), (3, 4), (4, 4), (2, 2), (3, 2), (4, 2), (3, 8), (6, 8), (9, 8), (12, 8), (6, 4))
RATES = (0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1, 1.5, 2, 3, 4)


@dataclass
class Proposal:
    pulse: Pulse
    rate: float
    offset: float
    first: float
    meter: tuple[int, int]
    count: int

    def position(self, t):
        return self.pulse.position(t) * self.rate + self.offset

    def clock(self):
        n, d = self.meter
        bars = np.arange(self.count + 1) * (4 * n / d)
        q = np.arange(len(self.pulse.times)) * self.rate + self.offset
        q = np.r_[0, q[(q > 1e-7) & (q < bars[-1] - 1e-7)], bars[-1]]
        t = self.pulse.time((q - self.offset) / self.rate)
        return Clock(t, q, bars, (self.meter,) * self.count, source=f"rank/{self.pulse.tag}")


@dataclass
class Pool:
    proposals: list[Proposal]
    features: tuple[str, ...]
    x: np.ndarray
    notes: np.ndarray
    pairs: np.ndarray

    def distinct(self):
        """One representative per signature, leading rest and approximate rate."""
        by_signature = {}
        ids = np.empty(len(self.proposals), int)
        for i, a in enumerate(self.proposals):
            duration = (a.pulse.times[-1] - a.pulse.times[0]) / (len(a.pulse.times) - 1)
            key = a.meter, a.first
            by_signature.setdefault(key, []).append((duration / a.rate, i))
        count = 0
        for items in by_signature.values():
            center = 0
            for period, i in sorted(items):
                if period > 1.10 * center:
                    center = period
                    count += 1
                ids[i] = count
        return ids


def anchored(seed):
    if seed is None:
        return
    gap = np.diff(seed.quarters)
    step = np.median(gap)
    if step <= 0 or np.median(abs(gap - step)) > 1e-6:
        return
    z = np.arange(seed.pickup, seed.quarters[-1] + 1e-6, step)
    if len(z) >= 2:
        yield Pulse(seed.time(z), "seed", 0.0)


def cues(d, notes, signals):
    e = evidence(d, notes)
    beat, down, _ = signals
    on, bass, _, _, _, _, entry, novelty = e.maps
    shape = np.array([beat, down, on, bass, entry, novelty])
    return maximum_filter1d(gaussian_filter1d(shape, 0.75, axis=1), size=3, axis=1)


def peaks(notes, pulse, maps):
    first, last = np.rint(notes[[0, -1], 0] * FPS).astype(int)
    result = []
    for z in maps[:2]:
        idx = find_peaks(z, distance=9, height=0.15)[0]
        idx = idx[(idx >= first - 4) & (idx <= last + 5)]
        result.append((pulse.position(idx / FPS), z[idx]))
    return result


def cadence(pulse, rate, zero, last, spq, detected, maps, lines):
    """Evaluate every phase on each possible half-quarter lattice once.

    A row contains arrival strength minus held notes, strength near each
    end, its variation and the number of notes crossing the boundary.
    Compare bar starts both to the midpoint and to all nominal beats.
    """
    # Onset, bass, harmonic change, entry after rest and downbeat.
    profile = maps[2] + 0.55 * maps[3] + 0.85 * maps[5] + 0.35 * maps[4] + 0.7 * maps[1]
    cache = {}
    base = np.arange(max(2, int(np.ceil(last * 2)) + 1))
    time = pulse.time((base / 2 + zero) / rate)
    frames = np.rint(time * FPS).astype(int).clip(0, len(profile) - 1)
    activity = lines[frames]
    accents = maps[[1, 3, 4, 5]][:, frames]
    support = {}
    for step in (1, 2, 3, 4, 6, 8, 9, 12, 16):
        for i in range(step):
            group = accents[:, i::step]
            a, h = activity[i::step].T
            if len(a):
                arc = np.array(
                    [a.mean() - h.mean(), a[:3].mean(), a[-3:].mean(), a.std(), h.mean()]
                )
                support[step, i] = group.mean(1), arc
            else:
                support[step, i] = np.zeros(4), np.zeros(5)

    def peak_fit(width, offset, k):
        edge = (-offset) % width
        key = width, edge, k
        if key not in cache:
            locations, weight = detected[k]
            residual = (locations * rate - zero - edge) / width
            sec = (residual - np.rint(residual)) * width * spq
            hits = np.dot(np.exp(-0.5 * (sec / 0.064) ** 2), weight)
            precision = min(1.0, hits / max(1.0, round(last / width) + 1))
            recall = hits / max(1e-6, weight.sum())
            cache[key] = 2 * precision * recall / max(1e-6, precision + recall)
        return cache[key]

    def accent(edge):
        i = round(float(pulse.time((edge + zero) / rate)) * FPS)
        return float(profile[i]) if 0 <= i < len(profile) else 0

    first = accent(0)

    def get(meter, lead):
        width = 4 * meter[0] / meter[1]
        beat = beat_size(meter)
        unit = peak_fit(beat, lead, 0)
        bar = peak_fit(width, lead, 1)
        quarter = peak_fit(1.0, lead, 0)
        half = peak_fit(width / 2, lead, 1)
        b, k, at = round(2 * width), round(2 * beat), -round(lead * 2)
        start, d = support[b, at % b]
        mid, h = support[b, (at + b // 2) % b]
        inside, u = support[k, at % k]
        _, all_notes = support[1, 0]
        strength = (start - inside) @ [0, 0.70, 0.60, 0.65] + (start - mid) @ [0, 0.45, 0, 0.40]
        held = 0.45 * (d[0] - h[0]) + 0.50 * (d[0] - u[0]) + 0.15 * (u[0] - all_notes[0])
        endings = 0.30 * (d[2] - h[2]) + 0.20 * (d[1] - h[1])
        contour = 0.23 * held + 0.15 * endings - 0.11 * d[3] - 0.1125 * d[4]
        jump = accent(width - lead) - first if lead else 0.0
        return unit, quarter, bar, half, start[0], jump, 0.50 * strength, contour

    return get


def consensus(signals, notes, seed):
    """Trust a compatible seed rate when its first bar and subdivision grid are supported."""
    if seed is None or seed.pickup:
        return 0.0
    dt = seed.times[0] - notes[0, 0]
    peak = maximum_filter1d(signals[:2], 9, axis=1)

    def mass(k, t):
        i = np.rint(t * FPS).astype(int).clip(0, peak.shape[1] - 1)
        return peak[k, i].mean() if len(i) else 0

    subdivision = np.cos(4 * np.pi * seed.position(notes[:, 0])).mean()
    return (
        np.exp(-0.5 * (dt / 0.10) ** 2)
        * mass(1, seed.downbeats)
        * max(subdivision, mass(0, seed.beats))
    )


def candidates(notes, pulse, maps, strength, pairs, lines, seed, quality):
    """Score common printed aliases without modifying any acoustic event.

    The coefficients are development choices. The work-grouped fit learns
    one multiplier per named term. Terms are relative scores within a clip.
    """
    echoes = recurrence(pulse, pairs)
    detected = peaks(notes, pulse, maps)
    tau = np.median(np.diff(pulse.times))
    base = pulse.position(notes[:, :2])
    near = notes[:, 0] <= notes[0, 0] + 0.06
    if seed is not None:
        old = np.median(np.diff(seed.times) / np.diff(seed.quarters))
        old_bar = old * 4 * seed.meters[0][0] / seed.meters[0][1]
    for rate in RATES:
        spq = tau / rate
        if not 0.185 <= spq <= 1.25:
            continue
        coords = base * rate
        zero = np.rint(np.median(coords[near, 0]) * 2) / 2
        on = coords[:, 0] - zero
        last, stop = on[-1], coords[:, 1].max() - zero
        duration = np.diff(coords, axis=1).ravel()
        grid = cadence(pulse, rate, zero, last, spq, detected, maps, lines)
        # Alignment to quarters, eighths, triplets and sixteenths. A half
        # quarter opening shift changes the sign of only the odd harmonics.
        q = [np.cos(2 * np.pi * k * on).mean() for k in (1, 2, 3, 4)]
        for meter in METERS:
            n, d = meter
            bar, beat = 4 * n / d, beat_size(meter)
            period = spq * bar
            beats = bar / beat
            if not (0.55 <= period <= 6.8 and 0.15 <= beat * spq <= 1.9):
                continue
            held = np.average(np.exp(2j * np.pi * on / beat), weights=duration.clip(0.08, 3) ** 0.7)
            agreement = 0.0
            if seed is not None:
                rate_match = np.exp(-5 * abs(np.log(spq / old)))
                bar_match = np.exp(-5 * abs(np.log(period / old_bar)))
                agreement = 0.2 * (rate_match + bar_match) + 1.5 * quality * rate_match * bar_match
            for i in range(round(2 * bar)):
                lead = i / 2
                count = max(1, int(np.ceil((max(stop - 0.3 / spq, last + 0.125) + lead) / bar)))
                item = Proposal(pulse, rate, lead - zero, lead, meter, count)
                u, qfit, b, h, down, jump, accent, contour = grid(meter, lead)
                q1, q2, q3, q4 = q
                if i % 2:
                    q1, q3 = -q1, -q3
                delay = max(0, -pulse.time((zero - lead) / rate) / spq)
                missing = (bar - lead) / beat if i else 0
                end = (stop + lead) / bar
                # A cut-time cue is informative when the detector persistently
                # marks half notes despite a comfortable quarter-note rate.
                cut = np.clip((spq - 0.38) / 0.12, 0, 1) * np.clip((0.7 - spq) / 0.13, 0, 1)
                logq = abs(np.log2(spq / 0.55))
                swing = q2 - q3
                compound = beat == 1.5
                yield (
                    item,
                    {
                        "downbeats": 1.5 * down + 1.6 * b + h,
                        "secondary": 7.5
                        * max(0, h - 0.61)
                        * (beats == 4 or compound)
                        * max(0, 1 - abs(period - 2.5) / 1.4),
                        "tempo": -0.26 * abs(np.log2(spq * beat / 0.57))
                        - 0.15 * abs(np.log2(period / 1.85))
                        - 0.10 * logq
                        - 0.35 * max(0, logq - 0.75)
                        - 0.65 * abs(np.log2(spq * beat / (0.62 * np.sqrt(3 / beats)))),
                        "pulse": 2.4 * u
                        + 0.65 * qfit
                        + 0.15 * (pulse.tag == "seed")
                        + 0.9 * pulse.strength / max(strength, 0.2),
                        "duration": 0.85 * q2
                        + 0.3 * q1
                        + 0.5 * max(q4, q3)
                        + 0.65 * (held * np.exp(2j * np.pi * lead / beat)).real,
                        "entry": 1.15 * (not i)
                        + 0.35 * jump
                        - 0.5 * missing
                        - 0.2 * (lead % beat != 0)
                        + 0.3 * (0 < missing <= 1)
                        - 0.10 * delay,
                        "closure": 0.08 * np.cos(np.pi * end)
                        + 0.08 * np.cos(0.5 * np.pi * end)
                        + 0.08 * np.cos(2 * np.pi * (last + lead) / bar)
                        + 0.12 * np.cos(2 * np.pi * (last + lead) / beat)
                        - 0.2 * abs(end - round(end)),
                        "motif": echoes(bar / rate),
                        "accent": accent,
                        "holds": contour,
                        "simple": 0.4 * (n == 4)
                        - 0.8 * (d == 8)
                        - 0.5 * (d == 2)
                        - 0.5 * (bar > 4)
                        - 0.3 * (d == 8 and beats != 2),
                        "cut": 5.5 * np.clip(u - qfit, 0, 0.4) * cut * (meter == (2, 2)),
                        "compound": compound
                        * (
                            1.3 * np.clip(swing, -1, 1)
                            + 0.3 * h
                            - 0.6
                            + 0.9 * max(0, swing)
                            + 0.5 * q2 * (beats == 2)
                        ),
                        "short": 0.55 * (n == 2 and d != 2) * max(0, 1 - abs(spq - 0.70) / 0.3),
                        "seed": agreement,
                    },
                )


def generate(d, events, seed=None):
    if seed is not None and not isinstance(seed, Clock):
        raise ValueError("Expected a conductor.Clock seed")
    raw = rows(events)
    pairs = motifs(raw)
    notes, signals = observations(d, raw)
    bank = list(paths(notes, signals))
    active = bank[0][0]
    maps = cues(d, active, signals)
    lines = contours(raw, maps.shape[1])
    strength = bank[0][1].strength
    bank.extend((active, p) for p in anchored(seed))
    quality = consensus(signals, active, seed)
    records = [
        row
        for a, p in bank
        for row in candidates(a, p, maps, strength, pairs, lines, seed, quality)
    ]
    cols = tuple(records[0][1])
    return Pool(
        [c for c, f in records], cols, np.array([list(f.values()) for c, f in records]), raw, pairs
    )
