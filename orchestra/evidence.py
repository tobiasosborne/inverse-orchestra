"""Learned domain adaptation and constrained orchestral labelling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import expit

from .parts import NTRAIN, PARTS, PERC


@dataclass(frozen=True)
class Event:
    start: float
    end: float
    pitch: int
    part: int
    confidence: float
    affinity: float
    roll: bool = False
    detached: bool = False


def contexts(m, emb, strength):
    """Sparse directed graph. Prefer nearby, spectrally similar sequential notes.
    A second graph sees simultaneous attacks even when their timbres differ.
    """
    t, off, p = m[:, :3].T
    i, j = cKDTree(t[:, None]).query_pairs(1.6, output_type="ndarray").T
    i, j = np.r_[i, j], np.r_[j, i]
    dt, dp = abs(t[i] - t[j]), p[j] - p[i]
    gap = np.where(t[j] >= t[i], t[j] - off[i], t[i] - off[j])
    sim = np.sum(emb[i] * emb[j], axis=1).clip(-1, 1)
    w = (
        np.exp(2.2 * (sim - 1) - abs(dp) / 5 - abs(gap) * 2.8 - dt * 0.42)
        * (dt > 0.075)
        * strength[j]
    )
    chord = np.exp(-0.5 * (dt / 0.059) ** 2) * strength[j]

    def mat(a):
        return csr_matrix((a, (i, j)), shape=(len(t), len(t)))

    graph = mat(w)
    graph = graph.multiply(1 / (0.14 + np.array(graph.sum(axis=1)))).tocsr()

    # Voice-leading, interval structure and register within the vertical chord.
    def pool(x):
        return np.bincount(i, weights=x, minlength=len(t))

    rel = [pool(chord * (dp == k)) for k in (-19, -12, -7, 0, 7, 12, 19)]
    rel += [
        pool(chord * (dp < 0)),
        pool(chord * (dp > 0)),
        pool(chord),
        pool(w),
        pool(w * (dp == 0)),
        pool(strength[j] * (dt < 0.65)),
        pool(strength[j] * (dt < 0.65) * (abs(dp) < 4)),
    ]
    return graph, np.sqrt(np.maximum(np.stack(rel, 1), 0))


def features(d):
    m = d["meta"]
    t, end, p = m[:, :3].T
    strength = np.maximum(m[:, 4], d["repair"])
    graph, ctx = contexts(m, d["emb"], strength)
    # Keep interpretable timbre scores and the lower-dimensional learned embedding.
    names = d["instruments"].tolist()
    timbres = [
        "flute",
        "oboe",
        "clarinet",
        "bassoon",
        "french_horn",
        "trumpet",
        "trombone",
        "timpani",
        "violin",
        "viola",
        "cello",
        "double_bass",
        "string_ensemble",
        "brass_section",
        "voice",
        "piano",
        "acoustic_guitar",
        "synth_strings",
        "harp",
    ]
    tim = np.sqrt(d["prob"][:, [names.index(n) for n in timbres]])
    regs = np.exp(-0.5 * ((p[:, None] - np.arange(24, 104, 4)) / 5) ** 2)
    dur = np.log(0.02 + end - t)
    X = np.column_stack(
        [
            p,
            regs,
            dur,
            strength,
            d["repair"],
            m[:, 3:],
            ctx,
            d["shape"],
            tim,
            graph @ tim,
            d["emb"],
            d["hidden"],
        ]
    ).astype(np.float32)
    return X, graph


def predict(weights, x):
    x = np.clip((x - weights["mean"]) / weights["scale"], -4.0, 4.0)
    all_predictions = []
    for i in range(len(weights["w1"])):
        hidden = x @ weights["w1"][i] + weights["b1"][i]
        hidden *= expit(hidden)
        all_predictions.append(expit(hidden @ weights["w2"][i] + weights["b2"][i]))
    return np.mean(all_predictions, axis=0)


def posteriors(d, weights):
    x, graph = features(d)
    return blend(d, predict(weights, x), graph)


def blend(d, raw, graph):
    """Apply the same range, timbre and neighbor rules to any candidate scores."""
    m, prob = d["meta"], d["prob"]
    real = raw[:, 0]
    cond = raw[:, 1:]
    names = d["instruments"].tolist()
    sizes = len(PARTS)
    score = np.zeros((len(m), sizes))
    score[:, :NTRAIN] = cond

    # Retain acoustic evidence for colours absent from the Beethoven training
    # excerpts. Voices use local rather than movement-wide presence.
    def acoustic(name):
        return prob[:, names.index(name)]

    for k, name in enumerate(
        [
            "flute",
            "oboe",
            "clarinet",
            "bassoon",
            "french_horn",
            "trumpet",
            "trombone",
            "timpani",
            "violin",
            "viola",
            "cello",
            "double_bass",
        ]
    ):
        trust = 0.49 if k in (5, 6) else 0.19
        score[:, k] = (1 - trust) * score[:, k] + trust * acoustic(name)
    for k, name in [
        (12, "voice"),
        (13, "voice"),
        (14, "harp"),
        (15, "harp"),
        (16, "piccolo"),
        (17, "tuba"),
        (19, "church_organ"),
        (20, "church_organ"),
    ]:
        u = acoustic(name)
        score[:, k] = u * (0.86 + 0.25 * (graph @ u))
    # A solo singer can be very clear locally but rare in a long movement.
    # Require a sustained region of vocal evidence to avoid labelling every
    # brief string vibrato as a choir.
    t = m[:, 0]
    vocal = acoustic("voice")
    lo, hi = np.searchsorted(t, t - 15), np.searchsorted(t, t + 15)
    strong = np.r_[0, np.cumsum((vocal > 0.72) & (real > 0.35))]
    total = np.r_[0, np.cumsum(real > 0.35)]
    density = (strong[hi] - strong[lo]) / (total[hi] - total[lo] + 6)
    score[:, 12:14] *= np.clip(density[:, None] / 0.115, 0, 1)
    # A repeated low brass timbre is outside the adaptation set.
    score[:, 6] = np.maximum(score[:, 6], 0.77 * acoustic("trombone"))
    score[:, 12] *= np.where(m[:, 2] < 54, 0.65, 1)
    score[:, 13] *= np.where(m[:, 2] >= 54, 0.55, 1)
    for k, part in enumerate(PARTS):
        score[(m[:, 2] < part.low) | (m[:, 2] > part.high), k] = 0
    score = 0.78 * score + 0.22 * (graph @ score)
    for k, part in enumerate(PARTS):
        score[(m[:, 2] < part.low) | (m[:, 2] > part.high), k] = 0
    return real, score


def events(d, weights, threshold=0.36, double=0.44):
    if not len(d["meta"]):
        return []
    return decode_events(d, *posteriors(d, weights), threshold, double)


def decode_events(d, pr, post, threshold=0.36, double=0.44):
    """Convert probabilities to events with the production decision rules."""
    meta = d["meta"]
    # Resolve duplicate attacks once, then allow multiple distinct timbres
    # for the same event. This preserves independent orchestral doublings.
    result = []
    taken = {}
    sustained = {}
    for i in np.argsort(-pr - 0.04 * d["repair"], kind="stable"):
        if pr[i] < threshold:
            continue
        a, b, p = meta[i, :3]
        p = int(p)
        key = int(a / 0.083)
        if any(abs(a - taken.get((p, h), -2)) < 0.083 for h in (key - 1, key, key + 1)):
            continue
        # A soft secondary peak inside an already sounding note with the
        # same release is more likely a ripple of that sustain than a repeat.
        if d["repair"][i] == 0 and any(
            x < a < y - 0.025 and abs(y - b) < 0.075 for x, y in sustained.get(p, [])
        ):
            continue
        taken[p, key] = a
        sustained.setdefault(p, []).append((a, b))
        best = np.argsort(-post[i], kind="stable")
        for rank, k in enumerate(best[:2]):
            if post[i, k] <= 0 or (rank and (post[i, k] < double or max(k, best[0]) >= NTRAIN)):
                break
            result.append(Event(float(a), float(b), p, int(k), float(pr[i]), float(post[i, k])))
    # Unpitched detections in exposed passages are often audience noise.
    # Require supporting pitched activity and a confident hit.
    if result:
        attacks = np.sort([v.start for v in result])
        drums = d["drum"]
        for p in np.unique(drums[:, 1]):
            hits = drums[drums[:, 1] == p]
            for group in np.split(hits, np.where(np.diff(hits[:, 0]) > 0.172)[0] + 1):
                a, _, v = group[0]
                v = group[:, 2].max()
                if np.searchsorted(attacks, a + 1) - np.searchsorted(attacks, a - 1) < 3:
                    continue
                if 41 <= p <= 53 and v >= 0.65:
                    if not any(
                        n.part == 7 and n.pitch == p and abs(n.start - a) < 0.08 for n in result
                    ):
                        result.append(
                            Event(
                                float(a),
                                float(group[-1, 0] + 0.23),
                                int(p),
                                7,
                                float(v),
                                float(v),
                                len(group) >= 4,
                            )
                        )
                elif v >= 0.845:
                    result.append(Event(float(a), float(a + 0.1), int(p), PERC, float(v), float(v)))
    return sorted(result, key=lambda n: (n.start, n.pitch, n.part))
