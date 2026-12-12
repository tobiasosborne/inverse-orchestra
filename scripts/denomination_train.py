"""Fit a conditional notation prior. Only fit and calibration labels are read."""

import json
from dataclasses import asdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from experiments.denomination import COUNTS, DEFAULT, UNITS, Model, design
from experiments.denomination.features import describe
from scripts.denomination_fetch import ROOT, selection, surname


def samples(split):
    if split not in ("fit", "cal"):
        raise ValueError("Expected fit or calibration data")
    catalog = list(selection())
    for key, d in json.loads((ROOT / f"{split}.json").read_bytes()).items():
        composer = surname(catalog[int(key.split("-")[0])][2])
        for condition in ("clean", "jitter"):
            with np.load(ROOT / "events" / split / f"{key}-{condition}.npz") as row:
                n, t, notes = int(row["n"]), row["times"], row["heard"]
            notes[:, :2] = np.interp(notes[:, :2], t, np.arange(len(t)))
            yield n, d, composer, notes, len(t) - 1


def fit(x, y):
    """Residual multinomial logistic regression over smoothed signature counts."""
    freq = np.bincount(y, minlength=len(UNITS)) / 2 + 0.5
    prior = freq / freq.sum()
    center, scale = x.mean(axis=0), np.maximum(0.05, x.std(axis=0))
    z = design(x, center, scale)
    target = np.eye(len(UNITS))[y]

    def objective(beta):
        p = softmax(np.log(prior) + z @ beta.reshape(z.shape[1], -1), axis=1)
        # Each work supplies two observations with a combined weight of one.
        loss = -0.5 * np.log(p[np.arange(len(y)), y]).sum() + 10 * beta @ beta
        grad = 0.5 * (z.T @ (p - target)).ravel() + 20 * beta
        return loss, grad

    weights = minimize(objective, np.zeros(z.shape[1] * len(UNITS)), jac=True, method="L-BFGS-B")
    if not weights.success:
        raise RuntimeError(weights.message)
    return prior, center, scale, weights.x.reshape(z.shape[1], -1)


def component(n, entries):
    x, y, groups = map(np.asarray, zip(*entries))
    prior, center, scale, beta = fit(x, y)
    gain = 0.0
    if len(y) - np.bincount(y).max() >= 20 and len(set(groups)) >= 5:
        for i, j in GroupKFold(n_splits=5).split(x, y, groups):
            base, mu, sigma, b = fit(x[i], y[i])
            p = softmax(np.log(base) + design(x[j], mu, sigma) @ b, axis=1)
            gain += np.log(p[np.arange(len(j)), y[j]] / base[y[j]]).sum() / len(y)
    print(n, "counts,", len(y) // 2, "songs, CV gain in nats", round(gain, 5))
    return prior, center, scale, beta if gain > 0 else np.zeros_like(beta)


def calibrate(model, observations):
    """One worst-case nonconformity per song across clean and disturbed events."""
    scores = {n: [] for n in COUNTS}
    for n, d, _, notes, length in observations:
        if n in scores:
            scores[n].append(model.predict(n, notes, length).probabilities.get(d, 0.0))
    for i, n in enumerate(COUNTS):
        p = np.sort(np.asarray(scores[n]).reshape(-1, 2).min(axis=1))
        k = (len(p) + 1) // 10
        model.threshold[i] = p[k - 1] if k else 0
        print(n, "counts,", len(p), "calibration songs, minimum p", round(model.threshold[i], 4))


def train():
    data = {n: [] for n in COUNTS}
    for n, d, composer, notes, length in samples("fit"):
        if n in data:
            data[n].append((describe(notes, length), UNITS.index(d), composer))
    fitted = [component(n, data[n]) for n in COUNTS]
    model = Model(*map(np.stack, zip(*fitted)), np.zeros(len(COUNTS)))
    calibrate(model, samples("cal"))
    with DEFAULT.open("xb") as f:
        np.savez(f, format="denomination-v1", **asdict(model))


if __name__ == "__main__":
    train()
