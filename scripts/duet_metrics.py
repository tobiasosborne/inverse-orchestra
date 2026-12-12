"""One-to-one matching of piano/violin attacks and simultaneous unisons."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def pair(ref, est, tol=0.1, player=True, release=False):
    """First maximize eligible matches, then minimize total attack displacement."""
    matches = []
    for p in np.intersect1d(ref[:, 2], est[:, 2]):
        i, j = np.flatnonzero(ref[:, 2] == p), np.flatnonzero(est[:, 2] == p)
        error = np.abs(ref[i, 0, None] - est[j, 0])
        ok = error <= tol + 1e-8
        if player:
            ok &= ref[i, 3, None] == est[j, 3]
        if release:
            allowed = np.maximum(0.05, (ref[i, 1] - ref[i, 0]) * 0.20)
            ok &= abs(ref[i, 1, None] - est[j, 1]) <= allowed[:, None] + 1e-8
        a, b = linear_sum_assignment(np.where(ok, error, 1e6))
        valid = ok[a, b]
        matches.extend(zip(i[a[valid]], j[b[valid]], strict=True))
    return np.array(matches, dtype=int).reshape(-1, 2)


def unisons(ref):
    a, b = np.flatnonzero(ref[:, 3] == 0), np.flatnonzero(ref[:, 3] == 1)
    joined = pair(ref[a], ref[b], player=False)
    return np.column_stack([a[joined[:, 0]], b[joined[:, 1]]])


def summary(correct, estimated, reference):
    return {
        "correct": int(correct),
        "estimated": int(estimated),
        "reference": int(reference),
        "f1": float(2 * correct / max(1, estimated + reference)),
        "precision": float(correct / max(1, estimated)),
        "recall": float(correct / max(1, reference)),
    }


def evaluate(ref, est):
    est = np.asarray(est).reshape(-1, 4)
    if not np.isfinite(est).all():
        raise ValueError("Nonfinite prediction")
    matches = pair(ref, est)
    result = {"player": summary(len(matches), len(est), len(ref))}
    for name, args in [
        ("pitch", {"player": False}),
        ("strict", {"tol": 0.05}),
        ("release", {"release": True}),
    ]:
        result[name] = summary(len(pair(ref, est, **args)), len(est), len(ref))
    for k, name in enumerate(("piano", "violin")):
        result[name] = summary(
            (ref[matches[:, 0], 3] == k).sum(), (est[:, 3] == k).sum(), (ref[:, 3] == k).sum()
        )
    # Both labeled attacks must be recovered. An omitted or merged voice is a miss.
    pairs = unisons(ref)
    recovered = np.isin(pairs, matches[:, 0]).all(axis=1)
    result["unisons"] = {"correct": int(recovered.sum()), "reference": len(pairs)}
    return result
