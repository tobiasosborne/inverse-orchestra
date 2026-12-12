"""Rank clocks from temporal, harmonic, attack and phrase evidence."""

from dataclasses import replace

import numpy as np

from .acoustics import FPS, evidence
from .clock import beat_size
from .meters import candidates


def support(e, t, kind):
    """Match detector peaks to the candidate grid in both directions."""
    peaks = e.peaks[kind]
    signal = e.maps[3 + kind]
    if not len(t) or not len(peaks):
        return 0.0, 0.0, 0.0
    anchors = t * FPS
    index = np.searchsorted(anchors, peaks)
    left = anchors[(index - 1).clip(0)]
    right = anchors[index.clip(max=len(t) - 1)]
    delta = np.minimum(abs(left - peaks), abs(right - peaks))
    weights = signal[peaks]
    recall = np.average(np.exp(-0.5 * (delta / 3.2) ** 2), weights=weights)
    precision = signal[e.frame(t)].mean()
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-8)


def recurrence(e, c, bars):
    """Same-phase repetition compared with displaced repetition.

    Sample the orchestration in twelve bins per bar. Compare with one
    and two bars later, and with an extra half bar of displacement.
    """
    if len(bars) < 3:
        return np.zeros(6)
    points = np.interp(np.arange(12 * (len(bars) - 1)) / 12, np.arange(len(bars)), bars)
    ix = e.frame(c.time(points))
    timbre = e.chroma[ix]
    rhythm = e.maps[[0, 1, 2, 5, 7]][:, ix].T
    rhythm -= rhythm.mean(axis=0)
    rhythm /= np.maximum(0.1, rhythm.std(axis=0))

    def match(lag):
        if lag >= len(ix):
            return np.zeros(2)
        return np.array(
            [
                np.sum(timbre[:-lag] * timbre[lag:], axis=1).mean(),
                np.mean(rhythm[:-lag] * rhythm[lag:]),
            ]
        )

    a, b = match(12), match(24)
    return np.r_[a, b, a - 0.5 * (match(6) + match(18))]


def features(e, c):
    notes = e.notes
    a, b, pitch = notes[:, :3].T
    meter = c.meters[0]
    size = 4 * meter[0] / meter[1]
    unit = beat_size(meter)
    bars = c.bars[int(bool(c.pickup)) :]
    dt = np.diff(c.times) / np.diff(c.quarters)
    spq = np.median(dt)
    down = c.time(bars[:-1])
    beats = c.beats
    pulse = c.times[:-1]
    x = c.position(a)
    y = c.position(b)
    duration = y - x
    # The pickup ends on a downbeat. Phase statistics and the written
    # subdivision vocabulary should be invariant to its length.
    phase = x - c.pickup
    f = {
        "quarter_seconds": spq,
        "bar_seconds": spq * size,
        "beat_seconds": spq * unit,
        "quarter_log_cost": abs(np.log(spq / 0.57)),
        "beat_log_cost": abs(np.log(spq * unit / 0.55)),
        "bar_log_cost": abs(np.log(size * spq / 1.97)),
        "tempo_cv": dt.std() / spq,
        "tempo_accel": np.mean(abs(np.diff(np.log(dt)))) if len(dt) > 1 else 0,
        "attacks_per_quarter": len(x) / c.bars[-1],
        "attacks_per_bar": len(x) / len(c.meters),
        "duration_short": np.mean(duration < 0.20),
        "duration_long": np.mean(duration > 1.25),
        "duration_med": np.median(duration),
        "gap_q": np.mean(np.diff(x) > 0.24) if len(x) > 1 else 0,
        "count": len(c.meters),
        "count_even": float(len(down) % 2 == 0),
        "length": size,
        "beat_unit": unit,
        "pulse_unit": np.median(np.diff(c.quarters)),
        "compound": float(meter[1] == 8 and meter[0] >= 6),
        "triple": float(meter[0] in (3, 9)),
        "duple": float(meter[0] in (2, 6)),
        "denominator": meter[1],
        "numerator": meter[0],
        "cut": float(c.source == "cut"),
        "rule": float(c.source == "joint-rule"),
        "joint": float(c.source.startswith("joint")),
        "change": float(c.source == "change"),
        "pickup": float(c.pickup > 0),
        "pickup_beats": c.pickup / unit,
        "partial": float(c.pickup % unit != 0),
        "lead": min(abs(c.times[0] - e.start) / spq, 2),
        "tail": min(abs(c.times[-1] - e.length) / spq, 4),
        "last_attack": (c.bars[-1] - x[-1]) / size,
        "first_down": e.maps[4, e.frame(down[0])] if len(down) else 0,
        "head_accent": e.maps[4, e.frame(c.times[0])],
        "pre_bar": float(c.pickup > 0 and not np.any(pitch[x < c.pickup - 0.13] < 52)),
    }
    for key, times, kind in (("down", down, 1), ("beat", beats, 0), ("pulse", pulse, 0)):
        pre, rec, both = support(e, times, kind)
        f[key + "_precision"] = pre
        f[key + "_recall"] = rec
        f[key + "_fit"] = both

    for j in (1, 2, 3, 4, 6, 8):
        for name, pos in (("quarter", phase), ("beat", phase / unit)):
            v = pos * j
            f[f"{name}_{j}"] = np.cos(2 * np.pi * v).mean()
            f[f"{name}_near_{j}"] = np.mean(abs(v - np.rint(v)) < 0.13)
    # Strong beats in lower voices and rests where a phrase starts.
    where = e.frame(down)
    mid = e.frame(c.time((bars[:-1] + bars[1:]) / 2))
    other = e.frame(beats)
    for name, z in zip(
        ("on", "bass", "off", "pulse", "bar", "level", "entry", "change"),
        e.maps,
        strict=True,
    ):
        avg = z[where].mean() if len(where) else 0
        f[name + "_at_bar"] = avg
        f[name + "_contrast"] = avg - (z[other].mean() if len(other) else 0)
        f[name + "_half"] = avg - (z[mid].mean() if len(mid) else 0)
    for key, value in zip(
        ("chroma", "rhythm", "chroma2", "rhythm2", "chroma_margin", "rhythm_margin"),
        recurrence(e, c, bars),
        strict=True,
    ):
        f["repeat_" + key] = value
    return f


def prior(f):
    """Untrained ranking for standalone use. Values are not probabilities."""
    return (
        2.0 * f["pulse_fit"]
        + 4.4 * f["down_fit"]
        + 1.7 * f["beat_fit"]
        + 0.55 * f["bass_contrast"]
        + 0.33 * f["on_contrast"]
        + 0.72 * f["change_contrast"]
        + 0.7 * f["entry_contrast"]
        + 0.55 * f["repeat_rhythm_margin"]
        + 0.45 * f["repeat_chroma_margin"]
        + 0.46 * f["beat_1"]
        + 0.62 * f["quarter_2"]
        + 0.78 * f["quarter_4"]
        - 0.8 * f["tempo_accel"]
        - 0.74 * f["quarter_log_cost"]
        - 0.36 * f["beat_log_cost"]
        - 0.2 * f["bar_log_cost"]
        - 0.38 * f["pickup"]
        - 0.2 * f["pickup_beats"]
        - 0.35 * f["lead"]
        - 0.08 * f["tail"]
        + 2.5 * f["cut"]
        + 0.18 * f["joint"]
        + 1.3 * f["rule"]
        + 0.45 * f["change"]
        + 1.4 * f["compound"] * max(0, f["beat_3"] - f["beat_2"])
        - 0.6 * (f["numerator"] in (5, 9, 12))
    )


def pool(d, events):
    e = evidence(d, events)
    bank = list(candidates(e))
    rows = [features(e, c) for c in bank]
    names = tuple(rows[0])
    x = np.array([list(row.values()) for row in rows])
    base = np.array([prior(row) for row in rows])
    return bank, names, x, adjust(bank, rows, base)


def adjust(bank, rows, base):
    """Use the joint phase path as a prior for free, expressive openings."""
    joint = next((i for i, c in enumerate(bank) if c.source == "joint-rule"), None)
    if joint is None:
        return base
    old = rows[joint]
    free = not any(c.source == "cut" for c in bank)
    # A long passage with conflicting downbeat evidence benefits from
    # a phase path selected jointly with tempo over the complete phrase.
    certainty = max(min(f["down_fit"], f["beat_fit"]) for f in rows)
    bonus = 1.55 * free * np.clip((0.96 - certainty) * 10, 0, 1)
    base[joint] += bonus
    for i, (c, f) in enumerate(zip(bank, rows, strict=True)):
        if c.source == "opening":
            # A convincing initial accent supports a complete bar.
            base[i] += 1.48 + bonus + 1.8 * (f["head_accent"] - 0.65)
        if c.source == "faster":
            # Pay for extra pulses unless both levels explain previously
            # unmatched peaks. Penalize weak intervening beat evidence.
            recall = min(
                f["beat_recall"] - old["beat_recall"],
                1.6 * (f["down_recall"] - old["down_recall"]),
            )
            precision = f["beat_precision"] - old["beat_precision"]
            base[i] += 1.48 + bonus + 10 * recall + 4 * precision - 0.25
    return base


def predict(model, names, x, base):
    # The model is fitted only on paths with complete clip boundaries.
    # Return the free reading when there is no acoustic cut evidence.
    with np.load(model, allow_pickle=False) as fit:
        if list(fit["features"]) != list(names):
            raise ValueError("Ranker and feature definitions disagree")
        z = ((x - fit["mean"]) / fit["scale"]).clip(-5, 5)
        scores = base.copy()
        if bool(fit["without_repeats"]):
            scores -= 0.55 * x[:, names.index("repeat_rhythm_margin")]
            scores -= 0.45 * x[:, names.index("repeat_chroma_margin")]
        if bool(fit["without_phrases"]):
            scores -= 0.72 * x[:, names.index("change_contrast")]
            scores -= 0.7 * x[:, names.index("entry_contrast")]
        cut = x[:, names.index("cut")] > 0
        if cut.any():
            # Center the correction so that a different number of cut
            # hypotheses does not produce a constant score shift.
            delta = z[cut] @ fit["weights"]
            scores[cut] += delta - np.median(delta)
        return scores


def select(bank, scores, limit):
    """Suppress rival warps of an otherwise identical written grid."""
    seen, out = set(), []
    for i in np.argsort(-scores, kind="stable"):
        c = bank[i]
        key = c.meters, c.pickup
        if key in seen:
            continue
        seen.add(key)
        out.append(replace(c, score=float(scores[i])))
        if len(out) >= limit:
            break
    return out


def rank(d, events, limit=8, model=None):
    bank, names, x, base = pool(d, events)
    scores = base if model is None else predict(model, names, x, base)
    return select(bank, scores, limit)
