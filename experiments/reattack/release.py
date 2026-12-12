"""Rank hypothetical note ends by timing, hand context and acoustic support."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

GRID = np.r_[np.arange(0.03, 0.31, 0.02), np.geomspace(0.32, 6.0, 23)]


def gaps(notes):
    """Return adjacent attack gaps and chord sizes without an all-notes distance matrix."""
    a, _, pitch = notes[:, :3].T
    result = np.empty((len(a), 8))
    for p in np.unique(pitch):
        on = pitch == p
        times = a[on]
        for j, distance in enumerate((127, 7, 0)):
            neighbors = np.sort(a[abs(pitch - p) <= distance])
            earlier = neighbors.searchsorted(times - 0.042)
            later = neighbors.searchsorted(times + 0.042, side="right")
            after = neighbors[later.clip(max=len(neighbors) - 1)] - times
            result[on, j] = np.where(later < len(neighbors), after, 10)
            result[on, j + 3] = np.where(earlier > 0, times - neighbors[earlier - 1], 10)
            if j < 2:
                result[on, j + 6] = later - earlier
    return result


def hypotheses(notes, chord):
    """Offer the original, following attack, and a dense short / coarse long grid."""
    a, b = notes[:, :2].T
    next_onset = chord[:, 0]
    return np.column_stack(
        [b - a, next_onset.clip(0.025, 6.0), np.broadcast_to(GRID, (len(a), len(GRID)))]
    )


def features(notes, activity=None, energy=None):
    """Construct one row per (note, possible end). Activity is estimated from the mix."""
    chord = gaps(notes)
    durations = hypotheses(notes, chord)
    count = durations.shape[1]
    ids = np.repeat(np.arange(len(notes)), count)
    a, b, p = notes[:, :3].T
    d = durations.ravel()
    length = b - a
    pitch = p[ids].astype(int) - 21
    t = a[ids] + d
    lead = d - length[ids]
    geom = [p[ids], length[ids], d, d / length[ids], lead, chord[ids]]
    for j in range(3):
        gap = chord[ids, j]
        geom.extend([d - gap, d / gap])
    times = np.sort(a)
    for lag in (0, 0.025):
        query = t + lag
        ix = np.searchsorted(times, query)
        geom.extend([query - times[(ix - 1).clip(0)], times[ix.clip(max=len(times) - 1)] - query])
    context = np.column_stack(geom).astype(np.float32)
    if activity is None:
        return durations, context, None
    offsets = np.array([-12, -6, -3, 0, 3, 6, 12])
    j = np.rint(t * 100).astype(int)[:, None] + offsets
    maps = activity[:, j.clip(0, activity.shape[1] - 1), pitch[:, None]].astype(np.float32)
    h = energy[(j // 2).clip(0, energy.shape[0] - 1), pitch[:, None]].astype(np.float32)
    attack = energy[
        np.rint((a[ids] + 0.05) * 50).astype(int).clip(0, len(energy) - 1), pitch
    ].astype(np.float32)
    mid = energy[
        np.rint((a[ids] + d * 0.5) * 50).astype(int).clip(0, len(energy) - 1), pitch
    ].astype(np.float32)
    high = np.maximum(attack, mid)
    acoustics = [
        maps[0].max(axis=1),
        maps[1],
        maps[2],
        maps[1, :, 1] - maps[1, :, -2],
        maps[2].max(1),
        attack,
        mid,
        h[:, 3],
        h[:, 5],
        h[:, 1],
        h[:, 5] - h[:, 1],
        h[:, -1] - high,
        h[:, 3] - high,
        h[:, 5] - high,
    ]
    return durations, context, np.column_stack([context, *acoustics]).astype(np.float32)


def fit(x, y):
    return HistGradientBoostingClassifier(
        max_leaf_nodes=19,
        max_iter=110,
        min_samples_leaf=140,
        l2_regularization=1.5,
        early_stopping=False,
        random_state=367,
    ).fit(x, y)


def choose(notes, score, durations):
    """Pick a duration near the most likely ending. Resolve same-key overlaps."""
    score = score.reshape(durations.shape)
    best = durations[np.arange(len(notes)), score.argmax(axis=1)]
    # Center the strongest mode, avoiding an average across two incompatible endings.
    weights = score**4 * (abs(durations - best[:, None]) < np.maximum(0.050, 0.19 * best[:, None]))
    refined = notes.copy()
    refined[:, 1] = notes[:, 0] + (durations * weights).sum(1) / weights.sum(1)
    for pitch in np.unique(notes[:, 2]):
        ids = np.flatnonzero(notes[:, 2] == pitch)
        i, j = ids[:-1], ids[1:]
        valid = notes[j, 0] > notes[i, 0]
        refined[i[valid], 1] = np.minimum(refined[i[valid], 1], notes[j[valid], 0])
    return refined


def refine_player(models, notes, player, split=None, levels=None, control=False):
    """Use acoustic support for piano and combine both estimates for violin."""
    if not len(notes):
        return notes.copy()
    activity = None if split is None else split[("pf_maps", "vn_maps")[player]]
    h, geom, full = features(notes, activity, None if levels is None else levels[player])
    timing, acoustic = models["release"][player]
    if full is None:
        score = timing.predict_proba(geom)[:, 1]
    else:
        score = acoustic.predict_proba(full)[:, 1]
        if player == 1 and not control:
            score = 0.5 * (score + timing.predict_proba(geom)[:, 1])
    return choose(notes, score, h)
