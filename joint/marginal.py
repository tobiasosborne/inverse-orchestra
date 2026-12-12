"""Approximate uncertainty across I, M and performance on the winning pulse grid."""

import csv
from pathlib import Path

import numpy as np
from scipy import sparse

from inverse.analysis import B
from orchestra.parts import PARTS
from orchestra.pulse import Grid

from .observations import OUT, load
from .score import build, sites, solve, stereo
from .search import TEMP, WEIGHT


def laplace(d, rows, choices, gains, ac):
    """Section-block Laplace approximation for spectral tilt and stereo pan.
    Linearize the normalized templates at the fitted, shared instrument bank.
    """
    mix, bank = ac
    selected = np.where(choices >= 0)[0]
    z = rows[choices[selected]]
    tau = float(d["tau"])
    prior_precision = np.diag([1 / 0.22**2, 1 / 0.18**2])
    freq = np.linspace(-1, 1, B)
    results = []
    for k in range(len(PARTS)):
        ix = np.where(z[:, 2] == k)[0]
        if len(ix) == 0:
            results.append(np.linalg.inv(prior_precision))
            continue
        samples = []
        pitches = []
        env = []
        for i in ix:
            a, b = z[i, 4:6].astype(int)
            t = np.arange(a, min(len(mix), b + min(17, int(3 * tau) + 1)))
            w = np.where(t == a, 0.73, 1.0)
            if k in (7, 14, 15):
                w *= np.exp(-0.064 * (t - a))
            w *= np.exp(-np.where(t >= b, t - b + 0.75, 0.0) / tau)
            env.extend(gains[selected[i]] * w)
            samples.extend(t)
            pitches.extend([int(z[i, 3])] * len(w))
        A = sparse.csr_matrix((env, (samples, pitches)), shape=(len(mix), 128))
        gram = (A.T @ A).toarray()
        base = bank[k]
        jac = []
        for deriv in (
            base * np.tile(freq, 2),
            np.column_stack([np.zeros((128, B)), 0.5 * base[:, :B]]),
        ):
            jac.append(deriv - base * (base * deriv).sum(1, keepdims=True))
        gram_jac = np.array([gram @ j for j in jac]).reshape(2, -1) @ np.array(jac).reshape(2, -1).T
        cov = np.linalg.inv(prior_precision + 2 * WEIGHT / TEMP * gram_jac)
        results.append(cov)
    return np.array(results)


def perturb(ac, offsets, pan):
    x, base = ac
    mid = base[:, :, :B] * np.exp(offsets[:, 0, None, None] * np.linspace(-1, 1, B))
    side = 0.5 * np.clip(pan + offsets[:, 1], -0.82, 0.82)[:, None, None] * mid
    bank = np.concatenate([mid, side], 2)
    bank /= np.linalg.norm(bank, axis=2, keepdims=True).clip(min=1e-8)
    return x, np.ascontiguousarray(bank, dtype="f")


def estimate(i, particles=6):
    folder = OUT / "mahler" / i
    d = load(Path(i + ".npz"))
    data = dict(np.load(folder / "posterior.npz"))
    controls = dict(np.load(folder / "performance.npz"))
    d["model"][:, :, 1] = controls["profile"]
    d["balance"] = controls["pan"]
    grid = Grid(data["times"], data["bars"], set(data["tuplets"]), int(data["denominator"]))
    rec = sites(d)
    ac = stereo(d)
    table = data["rows"], data["bounds"]
    cov = laplace(d, data["rows"], data["chosen"], data["amplitudes"], ac)
    rng = np.random.default_rng(763)
    offsets = np.einsum(
        "kij,bkj->bki", np.linalg.cholesky(cov), rng.normal(size=(particles, len(cov), 2))
    )
    draws = []
    for j, u in enumerate(offsets):
        state = solve(
            grid,
            rec,
            perturb(ac, u, d["balance"]),
            d["tau"],
            weight=WEIGHT,
            temperature=TEMP,
            rounds=3,
            seed=1137 + j,
            draws=14,
            table=table,
        )
        draws.append(state.draws[4:].copy())
    sample = np.vstack(draws)
    presence = (sample >= 0).mean(0)
    # Marginalize both note gate variants for each exact written note.
    rows = data["rows"]

    def symbol(j):
        if j < 0:
            return "rest"
        a, b, k, p = map(int, rows[j, :4])
        return f"{PARTS[k].name} {p} @{a}+{b - a}"

    from collections import Counter

    with open(folder / "uncertainty.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "site",
                "seconds",
                "bar",
                "written_choice",
                "presence",
                "support_for_choice",
                "strongest_alternative",
                "support_for_alternative",
            ]
        )
        for j, k in enumerate(data["chosen"]):
            t = int(rows[k, 0]) if k >= 0 else int(grid.tick(rec[j].time))
            bar = np.searchsorted(grid.bars, t, side="right")
            opt = symbol(k)
            votes = Counter(symbol(z) for z in sample[:, j])
            support = votes.pop(opt, 0)
            rival, rival_n = votes.most_common(1)[0] if votes else ("", 0)
            out.writerow(
                [
                    j,
                    round(rec[j].time, 4),
                    bar,
                    opt,
                    round(presence[j], 4),
                    round(support / len(sample), 4),
                    rival,
                    round(rival_n / len(sample), 4),
                ]
            )
    np.savez_compressed(
        folder / "draws.npz", samples=sample, pan_tilt_covariance=cov, tilt_pan_draws=offsets
    )
    print(
        i, len(rec), len(sample), float(np.mean((presence > 0.25) & (presence < 0.75))), flush=True
    )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    build()
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(estimate, "51324"))
