"""Independent written grid and aligned clock diagnostics on exposed panels."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.pulse import Q, make_grid

from . import duet_data as duet
from . import quartet_data as quartet
from .conductor_data import paths, sha
from .duet_written import click_f1, symbolic
from .quartet_reference import read


@dataclass
class Target:
    meters: tuple
    bars: np.ndarray
    notes: np.ndarray
    sources: dict
    down: np.ndarray | None = None
    beats: np.ndarray | None = None
    quarter_labels: np.ndarray | None = None


def target(r):
    """Used to create training labels and to grade saved predictions."""
    test = r["role"] == "test"
    key = r["id"]
    if r["corpus"] == "duet":
        folder = duet.GRADING if test else duet.DEV
        path = folder / (key + ".musicxml")
        score, grid, _, _ = symbolic(path)
        bars = np.r_[0, np.cumsum([float(n) for _, n in grid[0]])]
        meters = tuple(m for m, n in grid[0])
        notes = np.array([(bars[j] + float(x), p) for _, j, x, p, *_ in score])
        file = folder / (key + "_beats.csv")
        with file.open(encoding="utf-8-sig") as f:
            clicks = list(csv.DictReader(f))
        times = np.array([float(c["beat_time"]) for c in clicks])
        down = times[[c["beat_type"] == "db" for c in clicks]]
        return Target(meters, bars, notes, {str(v): sha(v) for v in [file, path]}, down, times)
    if r["corpus"] == "quartet":
        folder = quartet.GRADING if test else quartet.TRAINING
        path = folder / (key + ".krn")
        truth = read(path)
        grid = next(iter(truth.values()))["bars"]
        bars = np.r_[0, np.cumsum([float(n) for m, k, n in grid])]
        meters = tuple(tuple(map(int, m.split("/"))) for m, k, _ in grid)
        notes = np.array(
            [(float(t), p) for staff in truth.values() for t, d, p, *_ in staff["notes"]]
        )
        return Target(meters, bars, notes, {str(path): sha(path)})

    # BSED clips are aligned to excerpts, including fragments in some
    # works. Count every touched bar and preserve a leading rest.
    features = paths(r)[0]
    path = ANNOTATIONS / (features.stem + ".csv")
    real, rows = reference(features)
    signatures = {tuple(map(int, v["time_sig"].split("/"))) for v in rows}
    if len(signatures) != 1:
        raise ValueError("This diagnostic needs a fixed BSED reference signature")
    meter = signatures.pop()
    size = 4 * meter[0] / meter[1]
    starts = np.array([float(v["start_meas"]) for v in rows])
    origin = np.floor(starts.min())
    count = int(np.ceil(max(float(v["end_meas"]) for v in rows)) - origin)
    bars = np.arange(count + 1) * size
    notes = np.column_stack(((starts - origin) * size, real[:, 2], real[:, 0]))
    return Target(
        (meter,) * count,
        bars,
        notes,
        {str(path): sha(path)},
        quarter_labels=np.array([float(v["start_quarter"]) for v in rows]),
    )


def historical(r):
    key, corpus = r["sha256"], r["corpus"]
    if corpus == "bsed":
        # Reconstruct the baseline with its confidence weights.
        from orchestra.evidence import events

        feature, weights = paths(r)
        with np.load(feature) as f, np.load(weights) as w:
            notes = events(dict(f), dict(w))
            grid = make_grid(f["beat"], notes)
        bars = grid.bars / Q
        meters = tuple((int(k), grid.unit) for k in np.diff(bars))
        return Clock(grid.times, np.arange(len(grid.times)), bars, meters, source="orchestra")
    if corpus == "quartet":
        out = quartet.OUT if r["role"] == "test" else quartet.OUT.parent / "development"
        path = out / "predictions" / key / "linked/run.json"
        seal = json.loads((out / "seal.json").read_text())
        if seal["files"][str(path.relative_to(out))] != sha(path):
            raise ValueError("Original quartet prediction changed")
        record = json.loads(path.read_text())
        t = np.array(record["times"])
        bars = np.array(record["bars"]) / Q
        meters = tuple(tuple(m) for m in record["meters"])
        return Clock(t, np.linspace(0, bars[-1], len(t)), bars, meters, source="linked")
    record = json.loads((Path("outputs/metre/fixed") / key / "ledger.json").read_text())
    meter = tuple(record["meter"])
    bars = np.array(record["bars"]) / Q
    t = np.array(record["beats"])
    unit = 1.5 if meter == (6, 8) else 4 / meter[1]
    n = round(bars[-1] / unit)
    if len(t) <= n:
        t = np.r_[t, t[-1] + np.median(np.diff(t[-6:])) * np.arange(1, n + 2 - len(t))]
    return Clock(
        t[: n + 1],
        np.arange(n + 1) * unit,
        bars,
        (meter,) * (len(bars) - 1),
        record["pickup"] / Q,
        source="metre",
    )


def metrics(clock, truth):
    meter = clock.meters[0] == truth.meters[0]
    lengths = np.array_equal(clock.bars, truth.bars)
    result = {
        "meter": meter,
        "count": len(clock.meters) == len(truth.meters),
        "lengths": lengths,
        "grid": lengths and clock.meters == truth.meters,
        "error_bars": abs(len(clock.meters) - len(truth.meters)),
    }
    if truth.down is not None:
        result["down"] = click_f1(truth.down, clock.downbeats)["f1"]
        result["beat"] = click_f1(truth.beats, clock.beats)["f1"]
    if truth.notes.shape[1] == 3:
        # Absolute position in the excerpt at aligned reference attacks.
        # Neither an offset nor a scale is fitted before comparison.
        delta = abs(clock.position(truth.notes[:, 2]) - truth.notes[:, 0])
        result["clock"] = np.mean(delta <= 0.125)
        # Some exposed BSED items disagree between the measure and
        # start_quarter fields. Check both on identical predictions.
        quarter_error = abs(clock.position(truth.notes[:, 2]) - truth.quarter_labels)
        result["quarter_field"] = np.mean(quarter_error <= 0.125)
        result["late"] = np.mean(delta[np.argsort(truth.notes[:, 2])[len(delta) // 2 :]] <= 0.125)
    return result


def labels(bank, truth, notes):
    """Positive mass requires the full written span and the correct bars.

    Use same-pitch proximity to favor more accurate warps of the same
    grid, never to change the acoustic pulse path itself.
    """
    target = np.zeros(len(bank))
    for i, c in enumerate(bank):
        if not np.array_equal(c.bars, truth.bars):
            continue
        if truth.notes.shape[1] == 3:
            delta = abs(c.position(truth.notes[:, 2]) - truth.notes[:, 0])
        else:
            measured = c.position(notes[:, 0])
            delta = np.where(
                notes[:, 2, None] == truth.notes[:, 1],
                abs(measured[:, None] - truth.notes[:, 0]),
                np.inf,
            ).min(axis=0)
        near = np.exp(-0.5 * (delta / 0.115) ** 2).mean()
        target[i] = (1 if c.meters == truth.meters else 0.18) * (0.25 + 0.75 * near) ** 5
    return target


def paired(gains):
    """Resample complete works, keeping related recordings together."""
    delta = np.asarray(list(gains.values()), dtype=float)
    draws = np.random.default_rng(6251).choice(delta, size=(20000, len(delta))).mean(axis=1)
    return {
        "gains": gains,
        "mean": np.mean(delta),
        "interval": np.quantile(draws, (0.025, 0.975)).tolist(),
        "wins": int(sum(delta > 0)),
        "ties": int(sum(delta == 0)),
        "losses": int(sum(delta < 0)),
    }
