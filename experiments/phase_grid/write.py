"""Use a working local tempo model without relaxing the original timing audit."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from experiments.subdivision import _keep_order, _write
from experiments.subdivision import revise as triplets
from experiments.values import revise as lengths

from .timing import estimate


def revise(score, *, peer=None, duration=False, lag=True, pooled=False, tolerance=0.135, **options):
    source = lengths(score, move=False) if duration else score
    if not lag:
        return triplets(source, pooled=pooled, tolerance=tolerance)
    phases = estimate(score, peer=peer, **options)
    trial = replace(source, clock=phases.times(score))
    proposal, info = triplets(trial, pooled=pooled, tolerance=tolerance)
    wanted = {n.attack: n for n in proposal.notes}
    original = np.array([n.start for n in source.notes], int)
    starts = np.array([wanted[n.attack].start for n in source.notes], int)
    contact = np.array([a.start for _, a in source.rows()])
    bad = abs(score.time(starts) - contact) > tolerance
    starts[bad] = original[bad]
    lanes = defaultdict(list)
    for i, (_, a) in enumerate(source.rows()):
        lanes[a.chair, a.pitch].append(i)
    for indices in lanes.values():
        indices.sort(key=original.__getitem__)
    _keep_order(starts, original, lanes)
    stops = np.array(
        [
            wanted[n.attack].stop
            if (not bad[i] and starts[i] == wanted[n.attack].start)
            else n.stop
            for i, n in enumerate(source.notes)
        ],
        int,
    )
    for indices in lanes.values():
        if len(indices) > 1:
            stops[indices[:-1]] = np.minimum(stops[indices[:-1]], starts[indices[1:]])
    matches = starts == original
    same_ends = np.array_equal(stops, np.array([n.stop for n in source.notes]))
    result = source if matches.all() and same_ends else _write(source, starts, stops)
    if not set(result.alignment(tolerance)["outside"]) <= set(
        score.alignment(tolerance)["outside"]
    ):
        raise ValueError("Working lag escaped the original clock")
    return result, {
        "local_alignment": info,
        "lag_seconds": phases.lags.tolist(),
        "lag_ticks": phases.centers.tolist(),
        "moved": int((~matches).sum()),
        "refused": int(bad.sum()),
        "duration_rewrite": duration,
    }
