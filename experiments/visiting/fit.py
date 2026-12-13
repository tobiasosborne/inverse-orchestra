"""Estimate a bounded set of controls from early, exposed-in-development passages."""

from dataclasses import replace

import numpy as np
import soxr
from scipy.optimize import minimize
from scipy.signal import freqz_sos

from experiments.soloist.colour import motion, observations

from .features import CENTERS, bands, descriptor, distance, normalized, tuning, width_db
from .model import RATE, Ensemble, Gesture, Hall, Profile, Recorder
from .play import filter_row, group, perform, signal_chain, space

HALLS = (Hall(0.95, 0.20), Hall(1.35, 0.46), Hall(), Hall(2.15, 0.62), Hall(2.8, 0.90))


def gestures(reference, score):
    x = reference.mean(axis=1)
    cents, concentration = tuning(x)
    body = soxr.resample(x, RATE, 16000)
    measured = []
    for _, a in score.rows():
        if group(a.part) != 4 or a.start < 0 or a.end > len(x) / RATE:
            continue
        _, _, track, step = observations(body, a)
        pulse = motion(track, step)
        if pulse:
            measured.append(pulse)
    rate, depth = 1.0, 0.74
    if len(measured) >= 6:
        speed, size = np.median(measured, axis=0)
        rate = float(np.clip(round(float(1 + 0.8 * (speed / 5.5 - 1)), 2), 0.87, 1.18))
        depth = float(np.clip(round(float(size / 61), 2), 0.49, 0.95))
    tune = int(np.clip(np.round(cents), -24, 24)) if concentration > 0.12 else 0
    return Gesture(tune, rate, depth), {
        "tuning_cents": cents,
        "strength": concentration,
        "pulse_observations": len(measured),
        "median_rate_depth": np.median(measured, axis=0).tolist() if measured else [],
    }


def basis():
    def response(sections):
        return 20 * np.log10(abs(freqz_sos(sections, worN=CENTERS, fs=RATE)[1]))

    mic = np.column_stack(
        [
            response(filter_row(f, 1, kind)[None])
            for f, kind in ((185, "low"), (480, "peak"), (1760, "peak"), (3980, "high"))
        ]
    )
    tilt = response(filter_row(1240, 1, "high")[None]) - 0.5
    return mic, tilt, response(signal_chain(Recorder()))


def temporal_power(mid):
    # Optimize smoother, half-second-scale power, with a different
    # analysis window and temporal resolution than the held metric.
    raw = bands(mid, 4800, 2400)
    n = len(raw) // 4
    return raw[: n * 4].reshape(n, 4, -1).mean(1)


def balance(groups, reference, penalty, ensemble=True):
    """Fit context-varying section balance and broad, common equalization.

    The approximation adds incoherent powers. Validation re-renders
    waveforms including phase interference and the complete room.
    """
    source = np.stack([temporal_power(y.mean(axis=1)) for y in groups], axis=-1)
    goal = temporal_power(reference.mean(axis=1))
    breaks = max(1, len(goal) // 28)
    n = len(goal) // breaks
    goal = goal[: n * breaks].reshape(breaks, n, -1)
    source = source[: n * breaks].reshape(breaks, n, -1, len(groups))
    target = np.stack([normalized(piece) for piece in goal])
    mic, tilt, base = basis()
    log10 = np.log(10) / 10
    k = len(groups)

    def loss(x):
        eq = x[:4]
        level = x[4 : 4 + k]
        color = x[4 + k :]
        gain = base + mic @ eq
        spectrum = np.exp(log10 * (gain[:, None] + level + tilt[:, None] * color))
        p = source * spectrum
        total = p.sum(-1).clip(min=1e-18)
        ratio = total / total.sum((1, 2), keepdims=True)
        pred = np.log(ratio * n) / log10
        residual = np.maximum(-60, pred) - target
        error = np.sqrt(6.25 + residual**2)
        d = (pred > -60) * residual / error / error.size
        d = d - ratio * d.sum((1, 2), keepdims=True)
        section = (d[:, :, :, None] * p / total[:, :, :, None]).sum((0, 1))
        grad = np.r_[section.sum(1) @ mic, section.sum(0), tilt @ section]
        scale = penalty * np.r_[np.full(4, 0.0016), np.full(k, 0.0027), np.full(k, 0.004)]
        return float(error.mean() + (x**2) @ scale), grad + 2 * x * scale

    limits = [8, 7, 7, 9] + ([5.0] * k + [4.0] * k if ensemble else [0.0] * (2 * k))
    result = minimize(
        loss,
        np.zeros(len(limits)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-v, v) for v in limits],
        options={"maxiter": 90, "ftol": 1e-10},
    )
    if not np.isfinite(result.fun):
        raise ValueError("Invalid balance optimization")
    x = np.round(result.x, 3).tolist()
    return Ensemble(Gesture(), tuple(x[4 : 4 + k]), tuple(x[4 + k :])), Recorder(*x[:4])


def estimate(groups, reference, motion_control, *, ensemble=True):
    """Select a coarse hall, re-estimate the desks in that hall, then set the side gain."""
    draft, rec = balance(groups, reference, 1.0, ensemble)
    rule = replace(draft, gesture=motion_control)
    target = descriptor(reference)
    trials = []
    for hall in HALLS:
        measured = descriptor(perform(groups, Profile(rule, hall, rec)))
        diff = distance(target, measured)
        cost = (
            diff["bands"] + 0.25 * diff["color"] + 0.20 * diff["dynamics"] + 0.18 * diff["texture"]
        )
        trials.append(cost)
    hall = HALLS[int(np.argmin(trials))]
    rendered = np.zeros_like(groups)
    for i, stem in enumerate(groups):
        if np.any(stem):
            rendered[i] = space(stem, hall)
    desks, rec = balance(rendered, reference, 0.60, ensemble)
    profile = Profile(replace(desks, gesture=motion_control), hall, rec)
    observed = perform(groups, profile)
    scale = 10 ** ((width_db(reference) - width_db(observed)) / 20)
    rec = replace(rec, side=round(float(np.clip(scale, 0.02, 2.4)), 4))
    diagnostic = {"hall_costs": [round(x, 5) for x in trials]}
    if ensemble:
        # Stability diagnostic only. Retain the single joint fit as primary.
        halves = []
        for i in [0, 1]:
            use = np.arange(len(reference)) // (12 * RATE) % 2 == i
            subset, studio = balance(rendered[:, use], reference[use], 0.6)
            halves.append(
                Profile(
                    replace(subset, gesture=motion_control), hall, replace(studio, side=rec.side)
                ).values()
            )
        diagnostic["alternate_blocks"] = halves
    return replace(profile, recorder=rec), diagnostic
