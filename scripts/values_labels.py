"""Training labels and post-seal diagnostics. Never loaded by the reader."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from orchestra.corpus import reference
from symphony.score import PPQ

from .symphony_round import verify

ROOT = Path("outputs/symphony/beethoven-first")
SEALS = Path("benchmarks/symphony-first-seals.json")


def panel(passages):
    seal = json.loads(SEALS.read_text())["batches"]["beethoven-first"]["seal"]
    keys = verify(ROOT, seal, archived=True)
    inputs = json.loads((ROOT / "freeze.json").read_text())["inputs"]
    audio = [(Path(p), h) for p, h in inputs.items() if p.endswith(".wav")]
    if sorted(h for _, h in audio) != keys:
        raise ValueError("Missing or repeated audio")
    return [(p, h) for p, h in audio if int(p.name[5:7]) in passages]


def measure_labels(path, score):
    """Infer a *grading-only* scale from paired clocks, never from predicted values.

    BSED stores measure positions rounded to 0.001 bar. Read those fields
    rather than the inconsistent quarter field. Retain half-tick values.
    """
    refs, rows = reference(path)
    meters = {tuple(map(int, row["time_sig"].split("/"))) for row in rows}
    if len(meters) != 1:
        raise ValueError("Expected one meter for the aligned diagnostic")
    n, d = meters.pop()

    def positions(name):
        return np.rint(np.array([float(row[name]) for row in rows]) * 8 * n * PPQ / d) / 2

    tick = positions("start_meas")
    length = positions("end_meas") - tick
    base, group = np.unique(tick, return_inverse=True)
    knots, sec = np.array(score.clock).T
    heard = np.interp(refs[:, 0], sec, knots)
    x = np.array([np.median(heard[group == i]) for i in range(len(base))])
    # Median slope between the earlier and later halves of the attacks.
    gap = max(1, len(x) // 2)
    slope = np.median((x[gap:] - x[:-gap]) / (base[gap:] - base[:-gap])) if len(x) > 1 else 1
    ratios = np.array(
        [1 / 8, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1, 4 / 3, 1.5, 2, 3, 4, 6, 8]
    )
    scale = ratios[abs(np.log(ratios / max(slope, 0.01))).argmin()]
    return refs, length, scale


def pairs(score, refs, section=True):
    """Maximum number of attack matches first, then minimum total timing error."""
    events = [a for _, a in score.rows()]
    cost = abs(np.array([a.start for a in events])[:, None] - refs[:, 0])
    valid = (cost <= 0.1 + 1e-8) & (np.array([a.pitch for a in events])[:, None] == refs[:, 2])
    if section:
        valid &= np.array([a.part for a in events])[:, None] == refs[:, 3]
    i, j = linear_sum_assignment(np.where(valid, cost, len(events) + 1))
    ok = valid[i, j]
    return i[ok], j[ok]
