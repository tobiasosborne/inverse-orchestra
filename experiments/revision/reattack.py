"""One continuing note or two? Predict withheld blocks with equal-sized models."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.fft import rfft
from scipy.signal import find_peaks
from scipy.signal.windows import hann

from .challenge import summarize
from .tone import RATE, fit_players, hz

HALF = 1280  # 80 ms to either side
BLOCK = 128  # 8 ms analysis blocks
N = 2 * HALF
OFFSETS = np.array([-24, -12, 0, 12, 24])
TIMES = np.arange(-HALF, HALF) / RATE
AUX = ("plain", "wrong", "shift")


@dataclass(frozen=True)
class Boundary:
    source: int
    time: float


def markers(signal, pool, blocks, players):
    """Propose local peaks using detector support and harmonic magnitude flux.

    This candidate list is common to all arms. No phase measurements or
    supervised chamber acceptance scores enter the proposal stage.
    """
    padded = np.pad(signal, (256, 256))
    z = np.lib.stride_tricks.sliding_window_view(padded, 512)[::BLOCK]
    spec = abs(rfft(z * hann(512, sym=False).astype(np.float32), axis=1, workers=1))
    timeline = np.arange(len(spec)) * BLOCK / RATE
    others = np.array([n.start for n in pool.primary])
    found = []
    features = []
    flux = []
    for n in pool.primary:
        if n.start < pool.cut or n.end - n.start < 0.18:
            continue
        ii = np.flatnonzero((timeline >= n.start + 0.105) & (timeline <= n.end - 0.070))
        ii = ii[(ii >= 10) & (ii < len(spec) - 10)]
        if not len(ii):
            continue
        t = timeline[ii]
        # Support in a shifted view, even when no main-pass event survived.
        hit = np.zeros((len(t), len(blocks)))
        complete = np.zeros_like(hit)
        for k, d in enumerate(blocks):
            a = d["meta"]
            allowed = np.flatnonzero(
                (a[:, 2] == n.pitch) & (a[:, 0] > n.start + 0.09) & (a[:, 0] < n.end - 0.04)
            )
            for j in allowed:
                near = np.exp(-0.5 * ((t - a[j, 0]) / 0.025) ** 2)
                hit[:, k] = np.maximum(hit[:, k], near * a[j, 4])
                if d["repair"][j] > 0:
                    complete[:, k] = np.maximum(complete[:, k], near)
        neighbors = others[(others > n.start + 0.06) & (others < n.end + 0.03)]
        sync = np.zeros(len(t))
        if len(neighbors):
            sync = np.exp(-0.5 * (np.min(abs(t[:, None] - neighbors), axis=1) / 0.045) ** 2)

        voice = players[n.chair]
        h = voice.harmonics(n.pitch)
        bins = (
            np.rint(hz(n.pitch, voice.cents) * np.arange(1, len(h) + 1) * 512 / RATE)
            .astype(int)
            .clip(1, 255)
        )
        index = ii[:, None] + np.arange(-9, 10)
        values = spec[index[:, :, None], bins]
        body = np.sum(values * h, axis=2)
        mean = body.mean(1)
        low = body[:, 6:11].min(1)
        pre = body[:, :6].mean(1)
        post = body[:, 11:].mean(1)
        floor = mean * 0.05 + 1.0e-7
        dip = np.minimum(pre, post) - low
        increase = values[:, 11:15].mean(1) - values[:, 5:9].mean(1)
        rise = np.sum(np.maximum(0, increase) * h, axis=1)
        onset = 0.5 * rise / (mean + floor) + 0.4 * dip / (mean + floor)
        activity = onset + 0.55 * hit.max(1) + 0.38 * complete.max(1) + 0.24 * sync
        # Independently test nearby times within a sustained tone while
        # avoiding several proposals for a single physical transition.
        candidates = find_peaks(np.r_[-10, activity, -10], distance=16)[0] - 1
        for j in candidates:
            found.append(Boundary(n.source, float(t[j])))
            features.append(
                [
                    n.pitch / 12,
                    np.log(n.end - n.start),
                    np.log(t[j] - n.start),
                    np.log(n.end - t[j]),
                    sync[j],
                    hit[j].max(),
                    hit[j].sum(),
                    complete[j].max(),
                    complete[j].sum(),
                    (hit[j] > 0.05).sum(),
                ]
            )
            flux.append(
                [
                    onset[j],
                    rise[j] / (mean[j] + floor[j]),
                    dip[j] / (mean[j] + floor[j]),
                    np.log((pre[j] + floor[j]) / (post[j] + floor[j])),
                    np.log(mean[j] + 1.0e-7),
                    np.std(body[j]) / (mean[j] + floor[j]),
                ]
            )
    return tuple(found), np.asarray(features), np.asarray(flux)


@lru_cache(maxsize=24)
def _basis(pitch, cents, spectrum):
    """Common sinusoidal carrier grid, distinct zero- and one-reset envelopes."""
    frequency = hz(pitch, cents + OFFSETS)
    amp = np.asarray(spectrum)
    count = min(6, int(np.sum(amp > 0.0)))
    angle = 2 * np.pi * frequency[:, None, None] * TIMES[None, :, None] * np.arange(1, count + 1)
    carrier = np.concatenate([np.cos(angle), np.sin(angle)], axis=2)
    # Both have two real quadrature coefficients per partial and control
    # shape. The reset is a fast crossfade over a few milliseconds.
    change = np.stack([TIMES / (HALF / RATE), np.tanh(TIMES / 0.006)])
    change /= np.sqrt(np.mean(change**2, axis=1, keepdims=True))
    common = np.broadcast_to(carrier, (2, *carrier.shape))
    basis = np.concatenate([common, common * change[:, None, :, None]], axis=-1)
    # Regularize weak overtones more heavily. The template supplies only
    # these relative weights and the centre of the tuning search.
    ridge = 0.0015 * HALF / (np.tile(amp[:count], 4) ** 2 + 0.02)
    result = []
    for fold in (0, 1):
        keep = np.arange(N) // BLOCK % 2 == fold
        train = basis[:, :, keep, :]
        gram = train.swapaxes(-1, -2) @ train + np.diag(ridge)
        result.append(
            (
                keep,
                train.astype(np.float32),
                np.linalg.inv(gram).astype(np.float32),
                basis[:, :, ~keep, :].astype(np.float32),
            )
        )
    return result


def compare(x, note, voice):
    """Two-way cross-prediction. No test sample enters its coefficient fit."""
    y = np.asarray(x, np.float32)
    if y.shape != (N,):
        raise ValueError("Expected 160 ms of mono samples")
    prediction = np.empty((2, N), np.float32)
    fit = np.empty((2, 2))
    tune = np.empty((2, 2))
    for fold, (keep, train, inverse, test) in enumerate(
        _basis(note.pitch, voice.cents, tuple(voice.harmonics(note.pitch)))
    ):
        moment = train.swapaxes(-1, -2) @ y[keep]
        beta = (inverse @ moment[..., None])[..., 0]
        merit = np.sum(moment * beta, axis=-1)
        best = np.argmax(merit, axis=1)
        for k, j in enumerate(best):
            prediction[k, ~keep] = test[k, j] @ beta[k, j]
            fit[k, fold] = merit[k, j]
            tune[k, fold] = OFFSETS[j]
    scale = max(1e-10, float(y @ y))
    signed = np.sum((prediction - y) ** 2, axis=1, dtype=float) / scale
    # Magnitude error on one synthesized signal assembled entirely from
    # withheld predictions. Include both short and medium Fourier windows.
    frequency = []
    for size in (256, 1024):
        win = hann(size, sym=False).astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(np.vstack([y, prediction]), size, axis=1)
        power = abs(rfft(frames[:, :: size // 2] * win, axis=-1, workers=1))
        err = np.sum((power[1:] - power[0]) ** 2, axis=(1, 2), dtype=float)
        frequency.append(err / max(1e-10, float(np.sum(power[0] ** 2))))
    f = np.mean(frequency, axis=0)
    return {
        "signed": signed.tolist(),
        "power": f.tolist(),
        "fit": (fit.sum(1) / scale).tolist(),
        "cents": tune.tolist(),
    }


def describe(row):
    x, y = row["signed"]
    a, b = row["power"]
    r, s = row["fit"]
    return [
        x,
        y,
        x - y,
        (x - y) / (abs(1 - x) + abs(1 - y) + 0.03),
        a,
        b,
        a - b,
        (a - b) / (a + b + 0.02),
        r,
        s,
        s - r,
    ]


def observations(y, pool, blocks):
    """Score each proposed boundary in its local mixture context."""
    players = fit_players(y, pool.primary, len(y) / RATE * 0.35)
    wrong = players.permuted()
    candidates, detector, flux = markers(y, pool, blocks, players)
    scene, active = summarize(y, pool.primary, players, pool.cut)
    residual = scene.target - scene.rendered
    results = {name: [] for name in ("joint", *AUX)}
    for boundary in candidates:
        n = pool.primary[boundary.source]
        center = round(boundary.time * RATE)
        region = slice(center - HALF, center + HALF)
        x = residual[region].copy()
        atom = active[boundary.source].rendered
        start = center - HALF - atom.start
        voice = atom.waveform[start : start + N]
        if len(voice) != N:
            raise ValueError("Missing context for a sustained note")
        x += np.float32(atom.gain) * voice
        # Same note, but a different moment in the held-out half.
        split = round(pool.cut * RATE)
        other = split + (center - split + round(0.381966 * (len(y) - split))) % (len(y) - split)
        other = int(np.clip(other, split + HALF, len(y) - HALF))
        for name, signal, tone in (
            ("joint", x, players),
            ("plain", y[region], players),
            ("wrong", x, wrong),
            ("shift", y[other - HALF : other + HALF], players),
        ):
            results[name].append(describe(compare(signal, n, tone[n.chair])))
    return candidates, detector, flux, {k: np.asarray(v) for k, v in results.items()}


def split_at(score, boundaries, selected, probability):
    """Split only a unique existing attack. Preserve its outer endpoints."""
    groups = {}
    for i in selected:
        boundary = boundaries[i]
        groups.setdefault(boundary.source, []).append((boundary.time, i))
    events = []
    for n in score.attacks:
        cuts = sorted(groups.get(n.source, ()))
        if not cuts:
            events.append(n)
            continue
        points = [n.start, *[t for t, i in cuts], n.end]
        for j, (a, b) in enumerate(itertools.pairwise(points)):
            confidence = n.confidence if j == 0 else float(probability[cuts[j - 1][1]])
            events.append(
                replace(n, start=a, end=b, confidence=confidence, source=n.source if j == 0 else -1)
            )
    return tuple(sorted(events, key=lambda n: n.start))
