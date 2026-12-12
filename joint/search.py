"""Profiled MAP search and approximate conditionals on a beam of written scores."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.special import softmax

from inverse.analysis import B, kernels, learn
from orchestra.parts import PERC
from orchestra.pulse import Q

from . import meter
from .audio import inputs
from .score import sites, solve, stereo

WEIGHT = 0.84
AUDIO = 0.70
TEMP = 0.65


def decode_grid(d, records, ac, grid, steps=4, **kw):
    return solve(grid, records, ac, d["tau"], weight=WEIGHT, temperature=TEMP, rounds=steps, **kw)


def shared_update(d, state, ac):
    """Refit one common timbre field and panning vector given the current S.
    Line search against the full residual, with shrinkage to the initial bank.
    """
    ids = np.flatnonzero(state.chosen >= 0)
    z = state.rows[state.chosen[ids]]
    sol = np.column_stack([z[:, 4:6], z[:, 2:4], state.gain[ids]])
    v = np.column_stack([sol, [state.sites[i].confidence for i in ids]])
    anchors = sol[:, 2] != PERC
    proposed, bal, loggain = learn(
        d["y"],
        d["pan"],
        ac[1][:, :, :B],
        kernels(float(d["tuning"])),
        state.residual[:, :B],
        sol[anchors],
        v[anchors],
        d["model"],
    )
    # Build sparse activation A which exactly replays the envelope of each
    # written note. This enables evaluation of mixer moves without realigning.
    from scipy.sparse import csr_matrix

    sr = []
    sc = []
    sw = []
    for a, b, k, p, amp in sol:
        t = np.arange(int(a), min(len(d["y"]), int(b) + min(17, int(3 * d["tau"]) + 1)))
        y = np.where(t == a, 0.73, 1.0)
        if k in (7, 14, 15):
            y *= np.exp(-0.064 * (t - a))
        y *= np.exp(-np.where(t >= b, t - b + 0.75, 0.0) / float(d["tau"]))
        sr.extend(t)
        sc.extend([int(k) * 128 + int(p)] * len(t))
        sw.extend(amp * y)
    A = csr_matrix((np.array(sw, "f"), (sr, sc)), shape=(len(d["y"]), len(ac[1]) * 128))

    def energy(bank):
        resid = ac[0] - A @ bank.reshape(-1, ac[0].shape[1])
        return float(np.sum(resid**2, dtype=np.float64))

    before = energy(ac[1])
    penalty = float(0.002 * np.sum(loggain**2) + 0.55 * np.sum((d["balance"] - bal) ** 2))
    candidates = [{"step": 0.0, "error": before, "penalty": 0.0}]
    winner = d
    best = before
    for step in (1.0, 0.5):
        mix = {
            **d,
            "balance": d["balance"] * (1 - step) + bal * step,
            "model": d["model"] * (1 - step) + proposed * step,
        }
        err = energy(stereo(mix)[1])
        candidates.append({"step": step, "error": err, "penalty": penalty * step**2})
        if err + penalty * step**2 < best:
            best = err + penalty * step**2
            winner = mix
    return winner, candidates


def grid_cost(d, grid, state, actual=False):
    # Also charge for displacement and excessive modulation of the tempo path.
    gaps = np.diff(grid.times)
    timing = 0.22 * np.sum(np.minimum(5.0, (np.diff(np.log(gaps)) / 0.15) ** 2))
    return float(
        state.energy()[-1]
        + 0.94 * meter.cost(d, grid)
        + timing
        + (AUDIO * state.stats[3] if actual else 0)
    )


def infer(d, wave, beam=2, draws=10, passes=1):
    proposals = sites(d)
    ac = stereo(d)
    grids = meter.paths(d)
    pilot = decode_grid(d, proposals, ac, d["initial"], draws=0)
    d, calibration = shared_update(d, pilot, ac)
    del ac
    ac = stereo(d)
    candidates = []
    for name, g in grids:
        state = decode_grid(d, proposals, ac, g, draws=0)
        candidates.append(
            {
                "name": name,
                "coarse": grid_cost(d, g, state),
                "bars": len(g.bars) - 1,
                "numerator_counts": {
                    str(m): int(sum(np.diff(g.bars) == m * Q)) for m in (2, 3, 4, 6)
                },
            }
        )
        del state
    rank = np.argsort([v["coarse"] for v in candidates], kind="stable")
    # Preserve a second bar interpretation if the two leaders differ only in rubato.
    agenda = [int(rank[0])]
    for i in rank[1:]:
        if not np.array_equal(grids[i][1].bars, grids[rank[0]][1].bars):
            agenda.append(int(i))
            break
    for i in rank:
        if i not in agenda:
            agenda.append(int(i))
    audio = inputs(wave, d)
    finalists = []
    for r in agenda[:beam]:
        _tag, g = grids[r]
        state = decode_grid(
            d, proposals, ac, g, steps=5, pcm=audio, passes=passes, draws=draws, audio_weight=AUDIO
        )
        value = grid_cost(d, g, state, True)
        candidates[r].update(
            final=value,
            pcm=state.stats.tolist(),
            before=state.energy()[-2],
            after=state.energy()[-1],
            attacks=int((state.chosen >= 0).sum()),
        )
        if state.stats[3] > state.stats[0] + 0.005:
            raise ValueError("Waveform step increased objective")
        finalists.append((value, r, state))
    energy = np.array([v[0] for v in finalists])
    posterior = softmax(-(energy - energy.min()) / max(1.0, np.sqrt(len(proposals)) * 0.20))
    for (value, r, s), mass in zip(finalists, posterior):
        candidates[r]["beam_mass"] = float(mass)
    _, r, winner = min(finalists, key=lambda z: z[0])
    # The denominator is observationally ambiguous under a common rescaling.
    # Record the convention rather than pretending that PCM can identify it.
    if (
        np.mean(np.diff(winner.grid.bars) == 3 * Q) > 0.70
        and np.median(np.diff(winner.grid.times)) < 0.45
    ):
        winner.grid = replace(winner.grid, unit=8)
    diagnostics = {
        "candidates": candidates,
        "selected": candidates[r]["name"],
        "adaptation": calibration,
        "sites": len(proposals),
        "alternatives": len(winner.rows),
        "weight": WEIGHT,
        "audio_weight": AUDIO,
        "temperature": TEMP,
        "prior_energy": winner.trace.tolist(),
        "unit": winner.grid.unit,
    }
    return winner, d, diagnostics, pilot
