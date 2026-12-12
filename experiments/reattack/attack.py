"""Find previously missed violin attacks, including doubled and repeated notes."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .listen import FPS, HIGH, LOW


def lattice(fusion, split):
    """Offer the body of detected violin notes and short windows around other clues."""
    n = split["vn_maps"].shape[1] // 2
    mask = np.zeros((n, HIGH - LOW + 1), bool)
    for a, b, p, k in fusion:
        if LOW + 2 <= p <= HIGH - 1:
            stop = min(a + 3, b + 0.25) if k else a + 0.10
            mask[max(0, int((a - 0.10) * FPS)) : int(stop * FPS) + 1, int(p) - LOW] = True
    for a, b, p, w in split["vn_weak"]:
        if LOW + 2 <= p <= HIGH - 1:
            mask[max(0, int((a - 0.10) * FPS)) : int((a + 0.10) * FPS) + 1, int(p) - LOW] = True
    j, k = np.nonzero(mask)
    return j, k + LOW


def local(times, pitches, notes):
    """Return preceding interval and distances to the two closest same-key attacks."""
    result = np.full((len(times), 3), 10.0)
    for p in np.intersect1d(pitches, notes[:, 2]):
        idx = np.flatnonzero(pitches == p)
        same = notes[notes[:, 2] == p]
        t = times[idx]
        i = np.searchsorted(same[:, 0], t)
        result[idx, 0] = np.where(i > 0, t - same[i - 1, 0], 10)
        result[idx, 1] = np.where(i > 0, t - same[i - 1, 1], 10)
        result[idx, 2] = np.where(i < len(same), same[i.clip(max=len(same) - 1), 0] - t, 10)
    return result


def disputed(frames, pitches, fusion):
    violin = fusion[fusion[:, 3] == 1]
    ctx = local(frames / FPS, pitches, violin)
    return (ctx[:, 0] > 0.090) & (ctx[:, 2] > 0.090)


def features(frames, pitches, fusion, split, levels):
    t = frames / FPS
    p = pitches - 21
    violin = fusion[fusion[:, 3] == 1]
    piano = fusion[fusion[:, 3] == 0]
    cols = [p, local(t, pitches, violin), local(t, pitches, piano)]
    for notes in (violin, piano):
        times = np.r_[-10, notes[:, 0], 1e5]
        ii = times.searchsorted(t)
        cols.extend([t - times[ii - 1], times[ii] - t])
    for name in ("pf", "vn"):
        arrays = split[name + "_maps"]
        i = (frames[:, None] * 2 + np.array([-10, -5, -2, 0, 2, 4, 8, 12, 16])).clip(
            0, arrays.shape[1] - 1
        )
        cols.extend(arrays[:, i, p[:, None]])
    ix = (frames[:, None] + np.array([-6, -3, -1, 0, 1, 2, 3, 5, 8, 12])).clip(
        0, levels.shape[1] - 1
    )
    for h in levels:
        bands = h[ix, p[:, None]].astype(np.float32)
        pre = bands[:, :3].mean(1)
        post = bands[:, 4:8].mean(1)
        cols.extend(
            [pre, post, post - pre, post - bands[:, 2:6].min(1), bands[:, :, 1], bands[:, :, 2]]
        )
    return np.column_stack(cols).astype(np.float32)


def classifier(x, y):
    return HistGradientBoostingClassifier(
        max_leaf_nodes=15,
        min_samples_leaf=55,
        early_stopping=False,
        l2_regularization=1.5,
        max_iter=105,
        random_state=274,
    ).fit(x, y)


def propose(frames, pitches, score, threshold):
    blocked = set()
    out = []
    for j in np.argsort(-score, kind="stable"):
        if score[j] < threshold:
            break
        f, p = int(frames[j]), int(pitches[j])
        if (f, p) in blocked:
            continue
        blocked.update((s, p) for s in range(f - 5, f + 6))
        out.append((f / FPS, f / FPS + 0.20, p, 1))
    return np.asarray(sorted(out), dtype=float).reshape(-1, 4)


def occupancy(frames, pitches, notes):
    """Count competing keys or overtones and detect a sounding copy of the pitch."""
    times = frames / FPS
    active = np.zeros((len(frames), 7), np.int32)
    for a, b, p, _ in notes:
        i, j = np.searchsorted(times, [a - 0.06, max(a + 0.06, b - 0.06)])
        sl = slice(i, j)
        recent = abs(times[sl] - a) < 0.06
        held = (times[sl] - a > -0.05) & (times[sl] - b < -0.06)
        delta = abs(pitches[sl] - p)
        same = delta == 0
        partial = (delta == 12) | (delta == 19) | (delta == 24)
        active[sl] += np.column_stack(
            [
                held,
                recent,
                (held | recent) & partial,
                (held | recent) & same,
                (held | recent) & ~same,
                held & ~recent,
                held & ~recent & ~same,
            ]
        )
    active[:, 2:5] = active[:, 2:5] > 0
    active[:, 6] = active[:, 6] > 0
    return active


def neighborhood(frames, pitches, prob, radius):
    table = np.zeros((frames.max() + radius + 2, HIGH + 1))
    table[frames, pitches] = prob
    return table[(frames[:, None] + np.arange(-radius, radius + 1)).clip(0), pitches[:, None]]


def design(frames, pitches, events, split, levels, raw, specialists):
    """Compare two acoustic opinions to mixture evidence at disputed frames."""
    x = features(frames, pitches, events, split, levels)
    violin, piano = [occupancy(frames, pitches, events[events[:, 3] == k]) for k in (1, 0)]
    cols = [x, violin, piano]
    for specialist in specialists:
        prob = specialist.predict_proba(raw)[:, 1]
        window = neighborhood(frames, pitches, prob, 6)[:, 1:]
        cols.extend(
            [prob, window.max(1), window[:, :5].mean(1), window[:, 6:].mean(1), window.mean(1)]
        )
    # Existing violin activity raises the bar for another bow attack. Piano-only
    # evidence gets a lighter discount because genuine unisons are possible.
    occupied = (violin[:, 4] > 0) | (violin[:, 1] > 0) | (x[:, 1] < 0.145)
    gate = 0.5**occupied * 0.75 ** (piano[:, 3] > 0)
    return np.column_stack(cols).astype(np.float32), gate


def additions(models, events, split, levels, audio, control=False):
    from .listen import features as raw_features
    from .listen import spectrum

    frames, pitches = lattice(events, split)
    novel = disputed(frames, pitches, events)
    if not novel.any():
        return np.empty((0, 4))
    frames, pitches = frames[novel], pitches[novel]
    raw = raw_features(spectrum(audio), frames, pitches)
    specialists = models["specialists"][:1] if control else models["specialists"]
    x, gate = design(frames, pitches, events, split, levels, raw, specialists)
    ranker = models["mix"] if control else models["attack"]
    score = ranker.predict_proba(x)[:, 1]
    support = neighborhood(frames, pitches, score, 2).mean(1)
    return propose(frames, pitches, support * gate, 0.25)
