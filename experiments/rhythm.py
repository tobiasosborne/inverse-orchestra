"""Diagnostic search over global rebarrings with sounding times and parts frozen.

Ground truth selects the best candidate only for the oracle. No such output
is passed to the actual transcriber. Automatic selection fits on BSED 01–10.
"""

import json

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor

from orchestra.corpus import material
from orchestra.evidence import events
from orchestra.grade import counts, describe_reference, rendered, summarize
from orchestra.notation import arrange
from orchestra.pulse import Q, make_grid

from .bounds import OUT

# Tuples are (numerator, denominator, possible numbers of detected pulses/bar).
METERS = [
    (2, 4, [1, 2, 4]),
    (3, 4, [1, 3, 6]),
    (4, 4, [1, 2, 4, 8]),
    (2, 2, [1, 2, 4]),
    (3, 8, [1, 3]),
    (6, 8, [2, 3, 6]),
]


def hypotheses():
    return [(n, d, m, r) for n, d, periods in METERS for m in periods for r in range(m)]


def apply(rows, ticks, durations, h):
    n, d, m, r = h
    copy = rows.copy()
    copy[:, 4] = ((ticks - r * Q) % (Q * m)) / (Q * m)
    copy[:, 5] = n * 100 + d
    copy[:, 6] = durations / (Q * m)
    return copy


def risk_features(h, pulse, db, attack, bass, hold, ticks, durations):
    n, d, m, r = h
    idx = np.arange(len(db))
    down = idx % m == r
    quarter_span = 4 * n / d
    qpm = 60 * quarter_span / (m * pulse)
    feat = [n, d, m, quarter_span, pulse * m, qpm, abs(np.log(qpm / 108))]
    for series in (db, attack, bass, hold):
        x = series[down]
        feat.extend(
            [
                x.mean() if len(x) else 0.0,
                x.mean() - series.mean() if len(x) else 0.0,
                x.std() if len(x) else 0.0,
                np.mean((series[m:] - series[:-m]) ** 2) if len(series) > m else 0.0,
            ]
        )
    pos = ((ticks / Q - r) % m) / m
    dur = durations / Q / m
    for v in (pos, dur):
        for part in (1, 2, 3, 4, 6, 8, 12, 16):
            feat.append(np.mean(np.abs(v * part - np.rint(v * part)) < 0.001))
    feat.extend(
        [
            (pos + dur > 1.001).mean(),
            (np.abs(pos + dur - 1) < 0.001).mean(),
            (dur * quarter_span < 0.24).mean(),
            (dur * quarter_span > 3.01).mean(),
        ]
    )
    return feat


def candidate_set(path, wt):
    d = dict(np.load(path))
    ev = events(d, wt)
    g = make_grid(d["beat"], ev)
    s = arrange(ev, g, d["env"])
    est = rendered(s)
    ticks = np.rint(g.tick(est[:, 0])).astype(int)
    durations = np.rint(g.tick(est[:, 1])).astype(int) - ticks
    signal = maximum_filter1d(expit(d["beat"][1]), 7)
    db = signal[np.rint(g.times[:-1] * 50).astype(int).clip(0, len(signal) - 1)]
    attack, bass, hold = [np.zeros(len(db)) for _ in range(3)]
    for i, t in enumerate(ticks):
        if t % Q:
            continue
        attack[t // Q] += 1
        bass[t // Q] += int(est[i, 2] < 53)
        hold[t // Q] += durations[i] / Q
    inputs = (
        np.median(np.diff(g.times)),
        db,
        np.log1p(attack),
        np.log1p(bass),
        np.log1p(hold),
        ticks,
        durations,
    )
    x = np.array([risk_features(h, *inputs) for h in hypotheses()])
    # Only now read labels, for supervision on train or retrospective scoring.
    ref = describe_reference(path)
    base = counts(ref, est, written=True)
    truth = []
    for h in hypotheses():
        if not (ref[:, 5] == h[0] * 100 + h[1]).any():
            truth.append(0)
            continue
        truth.append(int(counts(ref, apply(est, ticks, durations, h), written=True)[0]))
    return x, np.array(truth), base


def main():
    wt = dict(np.load("weights/sections.npz"))
    train = [candidate_set(p, wt) for p in material("train")]
    x = np.concatenate([a for a, _, _ in train])
    y = np.concatenate([2 * b / (c[1] + c[2]) for _, b, c in train])
    ranker = ExtraTreesRegressor(
        n_estimators=160, min_samples_leaf=4, random_state=710, n_jobs=2, max_features=0.65
    ).fit(x, y)
    result = {"hypotheses": len(hypotheses())}
    for split in ("dev", "test"):
        rows = {}
        for p in material(split):
            feats, hit, tally = candidate_set(p, wt)
            choice = int(ranker.predict(feats).argmax())
            rows[p.stem] = {
                "baseline": tally.tolist(),
                "automatic": int(hit[choice]),
                "automatic_choice": hypotheses()[choice],
                "best_global": int(hit.max()),
                "oracle_with_original": int(max(tally[0], hit.max())),
            }
        base = np.sum([r["baseline"] for r in rows.values()], axis=0)
        data = {"original": summarize(base)}
        for method in ("automatic", "best_global", "oracle_with_original"):
            data[method] = summarize((sum(r[method] for r in rows.values()), *base[1:]))
        result[split] = {"summary": data, "files": rows}
        print(split, data, flush=True)
    (OUT / "rhythm.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
