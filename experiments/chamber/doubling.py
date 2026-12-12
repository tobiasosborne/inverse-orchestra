"""Look for a second player on a pitch inside a gap in their line."""

import numpy as np

from .trajectory import support


def vacancies(d, seats, path, active):
    """Offer the same pitch to other chairs, with both time neighbors visible."""
    k = len(seats)
    t, b, _ = d["notes"].T
    i, j = np.nonzero(active[:, None] & (np.arange(k) != path[:, None]))
    first, second = np.full(len(i), -1), np.full(len(i), -1)
    for chair in range(k):
        ids = np.flatnonzero(active & (path == chair))
        row = np.flatnonzero(j == chair)
        a = np.searchsorted(ids, i[row])
        valid = a > 0
        first[row[valid]] = ids[a[valid] - 1]
        valid = a < len(ids)
        second[row[valid]] = ids[a[valid]]
    _, _, off = support(d, seats)
    left_gap = t[i] - b[first]
    right_gap = t[second] - b[i]
    left_ok = (first < 0) | ((t[i] - t[first] > 0.066) & (left_gap > -0.109))
    right_ok = (second < 0) | ((t[second] - t[i] > 0.066) & (right_gap > -0.109))
    keep = left_ok & right_ok & (off[i, j] == 0)
    return i[keep], j[keep], first[keep], second[keep]


def double_features(d, seats, path, active):
    """No proposal can use the same gap twice at selection."""
    i, j, a, b = vacancies(d, seats, path, active)
    owner = path[i]
    sections = np.array([s.section for s in seats])
    t, e, p = d["notes"].T
    env = d["env"]
    ix = np.clip((t[i] * 50 + 3).astype(int), 0, len(env) - 1)
    _, prob, _ = support(d, seats)
    lo, hi = np.minimum(owner, j), np.maximum(owner, j)
    slope = np.sign(owner - j)
    sim = d["emb"][:, 0].astype(float)
    features = [
        (sections[j] == sections[owner]),
        hi - lo,
        (lo == 0),
        (hi == len(seats) - 1),
        np.log(0.01 + e[i] - t[i]),
        d["meta"][i, 4],
        np.log(0.0001 + prob[i, j]),
        np.log(0.0001 + prob[i, owner]),
        np.log(1.0e-6 + env[ix]) - np.log(1.0e-6 + np.quantile(env, 0.75)),
        d["observed"][i].sum(axis=1),
    ]
    for h, g in [(a, t[i] - e[a]), (b, t[b] - e[i])]:
        valid = h >= 0
        features.extend(
            [
                valid,
                np.where(valid, g, 1.0).clip(-0.1, 1.0),
                np.exp(-abs(g) / 0.065) * valid,
                np.exp(-abs(g) / 0.3) * valid,
                np.where(valid, abs(p[h] - p[i]), 12).clip(0, 20),
                (valid & (p[h] == p[i])),
                valid * np.sign(p[h] - p[i]) * slope,
                np.einsum("nd,nd->n", sim[i], sim[h]) * valid,
            ]
        )
    select = (1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 24, 25, 26, 27)
    for values in (d["local"][:, select], d.get("beating")):
        if values is not None:
            relative = (values - np.median(values, axis=0)) / np.maximum(2.0e-6, values.std(axis=0))
            features.append(relative[i])
    return i, j, np.column_stack(features)


def select(d, seats, path, active, model, threshold):
    from scipy.special import expit

    i, j, features = double_features(d, seats, path, active)
    p = expit(model.apply(features))
    t, e, _ = d["notes"].T
    taken = set()
    used = [[] for _ in seats]
    result = {}
    for pos in np.argsort(-p, kind="stable"):
        if p[pos] < threshold:
            break
        note, chair = i[pos], j[pos]
        if note not in taken and not any(
            min(e[note], e[prev]) - max(t[note], t[prev]) > 0.02 for prev in used[chair]
        ):
            taken.add(note)
            used[chair].append(note)
            result[note] = (int(chair), float(p[pos]))
    return result
