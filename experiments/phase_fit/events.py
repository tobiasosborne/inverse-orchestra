"""Event-conditioned auditions and a fixed-time, detector-free inventory test."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import soxr

from experiments.revision.tone import RATE, fit_players

from . import METRICS, Loss, Plan, Source, fit

DEFAULT = Plan()
PAST = replace(DEFAULT, forward=True)
STEADY = replace(DEFAULT, drift=False)
SHIFT = PAST.slices[2].start - DEFAULT.slices[2].start
SPAN = DEFAULT.size + SHIFT
PITCHES = tuple(range(28, 97))
INTERVAL = 0.40
METHODS = (
    "detector",
    "signed",
    "complex",
    "magnitude",
    "blind",
    "steady",
    "alone",
    "shift",
    "both",
    "sham",
)
RATES = (0.20, 0.01)


def _predict(x, sources, context, plan):
    left, right, held = plan.split(x)
    return fit(left, right, sources, context, plan=plan), held


def inventory(y):
    """Offer the same pitches everywhere without any proposed attacks or chairs.

    Two fits share a target but the forecast variant can use only past audio.
    For the timing null, give each fit a different cell's designated target.
    No target ever enters any fit in this test.
    """
    sources = [Source(k) for k in PITCHES]
    starts = np.arange(len(y) // 2, len(y) - SPAN, round(INTERVAL * DEFAULT.rate))
    if len(starts) < 3:
        raise ValueError("Too little audio for a timing control")
    relative = PAST.slices[2]
    targets = [y[i + relative.start : i + relative.stop].copy() for i in starts]
    rows = {name: [] for name in ("center", "past", "steady", "shift")}
    for j, i in enumerate(starts):
        cell = y[i : i + SPAN]
        interp, _ = _predict(cell[SHIFT:], sources, (), DEFAULT)
        steady, _ = _predict(cell[SHIFT:], sources, (), STEADY)
        past, _ = _predict(cell[: PAST.size], sources, (), PAST)
        other = (j + round(len(starts) * 0.381966)) % len(starts)
        for arm, model, truth in (
            ("center", interp, j),
            ("past", past, j),
            ("steady", steady, j),
            ("shift", interp, other),
        ):
            rows[arm].append(model.evaluate(targets[truth]).gains)
    # Align the sham predictions with the target cell they actually faced.
    rows["shift"] = np.roll(rows["shift"], round(len(starts) * 0.381966), axis=0)
    return {"starts": starts, **{k: np.asarray(v) for k, v in rows.items()}}


def positions(start, stop, total):
    """Up to three non-overlapping 112 ms supports distributed across a proposal."""
    a, b = [round(u * DEFAULT.rate) for u in (start, stop)]
    length = DEFAULT.size
    if b <= a or total < length:
        raise ValueError("Invalid proposed span or recording")
    n = min(3, max(1, (b - a) // length))
    # For very short proposals their context can extend beyond the note.
    centers = a + np.rint((b - a) * (np.arange(n) + 0.5) / n).astype(int)
    return (centers - length // 2).clip(0, total - length)


class Reader:
    """One local player profile and a fixed, annotation-free list of neighbors."""

    def __init__(self, y, notes, *, opening=True):
        self.y = np.asarray(y)
        if self.y.ndim != 1 or len(y) < DEFAULT.rate or not np.isfinite(y).all():
            raise ValueError("Expected finite 48 kHz mono samples")
        self.notes = tuple(notes)
        self.starts = np.array([a.start for a in self.notes])
        self.ends = np.array([a.end for a in self.notes])
        self.opening = opening
        length = round(0.35 * len(y))
        offset = 0 if opening else len(y) - length
        # The resampler sees only this distant excerpt. The actual tests
        # always receive unfiltered samples from the original recording.
        seed = soxr.resample(y[offset : offset + length], DEFAULT.rate, RATE, quality="HQ")
        t = offset / DEFAULT.rate
        examples = [
            replace(n, start=n.start - t, end=n.end - t) for n in self.notes if n.start >= t
        ]
        self.players = fit_players(
            seed, examples, len(seed) / RATE, chairs=[n.chair for n in self.notes]
        )
        self.sources = tuple(Source.from_note(n, self.players) for n in self.notes)

    def neighbors(self, i, exclude):
        a = i / DEFAULT.rate
        b = a + DEFAULT.size / DEFAULT.rate
        overlap = np.minimum(b, self.ends) - np.maximum(a, self.starts)
        nearby = [j for j in np.flatnonzero(overlap >= 0.040) if j not in exclude]
        order = sorted(nearby, key=lambda j: (-overlap[j], self.notes[j].pitch, j))
        return [self.sources[j] for j in order[:5]]

    def assess(self, options, *, exclude=(), controls=True):
        """Challenge all notes of one span against the identical common background."""
        if not options:
            raise ValueError("No hypothetical notes")
        note = options[0]
        if any((n.start, n.end) != (note.start, note.end) for n in options):
            raise ValueError("Altering the observation window is prohibited")
        offers = [Source.from_note(n, self.players) for n in options]
        starts = positions(note.start, note.end, len(self.y))
        results = {"center": []}
        if controls:
            results.update(steady=[], alone=[], shift=[])
        for i in starts:
            if (self.opening and i < round(0.35 * len(self.y))) or (
                not self.opening and i + DEFAULT.size > round(0.65 * len(self.y))
            ):
                raise ValueError("Profile and tested block must be disjoint")
            x = self.y[i : i + DEFAULT.size]
            bg = self.neighbors(i, exclude)
            model, held = _predict(x, offers, bg, DEFAULT)
            results["center"].append(model.evaluate(held))
            if controls:
                steady, _ = _predict(x, offers, bg, STEADY)
                alone, _ = _predict(x, offers, (), DEFAULT)
                results["steady"].append(steady.evaluate(held))
                results["alone"].append(alone.evaluate(held))
                # Control uses fit blocks from a disjoint location, the same
                # chairs and hypotheses, and the original unseen target.
                length = len(self.y) // 2 - DEFAULT.size
                origin = len(self.y) // 2 if self.opening else 0
                j = origin + (i - origin + round(0.381966 * length)) % length
                if abs(j - i) < DEFAULT.size:
                    raise ValueError("Timing null overlaps the original block")
                wrong, _ = _predict(self.y[j : j + DEFAULT.size], offers, bg, DEFAULT)
                results["shift"].append(wrong.evaluate(held))
        return {name: Loss.combine(rows) for name, rows in results.items()}

    def features(self, trials):
        """Each row measures the same five pitches on the same held blocks."""
        result = []
        for n in trials:
            choices = [replace(n, pitch=n.pitch + d) for d in (0, -1, 1, -12, 12)]
            outcome = self.assess(choices, exclude=(n.source,))
            result.append(
                [
                    *outcome["center"].gains.T,
                    *(outcome[k].gain("signed") for k in ("steady", "alone", "shift")),
                ]
            )
        return np.asarray(result)


def _features(gains, method):
    g = gains[:, (*METRICS, "steady", "alone", "shift").index(method), :]
    x = g[:, 0]
    near = g[:, 1:3].max(axis=1)
    octave = g[:, 3:].max(axis=1)
    # Preserve the sign and damp the influence of a near-silent target.
    return np.arcsinh(np.column_stack([x, near, octave, x - near, x - octave]) / 0.02)


def evidence(prior, gains, method):
    """Keep the original detector matrix, changing only the added loss features."""
    if method not in METHODS:
        raise ValueError("Unknown observation model")
    if method == "detector":
        return prior
    if method in {"both", "sham"}:
        other = "signed" if method == "both" else "shift"
        return np.column_stack((prior, _features(gains, "blind"), _features(gains, other)))
    return np.column_stack((prior, _features(gains, method)))
