"""One-to-one note and score evaluation. No reference alignment is fitted."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .corpus import material, reference
from .evidence import events
from .notation import arrange
from .parts import PARTS, PERC
from .pulse import Q, make_grid


def counts(ref, est, tol=0.1, section=True, offset=False, written=False):
    """Match each prediction at most once. Same-pitch doublings count separately."""
    if len(ref) == 0 or len(est) == 0:
        return np.array([0, len(est), len(ref)])
    dt = np.abs(ref[:, 0, None] - est[:, 0])
    can = (dt <= tol + 1e-8) & (ref[:, 2, None] == est[:, 2])
    if section:
        can &= ref[:, 3, None] == est[:, 3]
    if offset:
        allowed = np.maximum(0.05, (ref[:, 1] - ref[:, 0]) * 0.20)
        can &= np.abs(ref[:, 1, None] - est[:, 1]) <= allowed[:, None] + 1e-8
    if written:
        # Meter, position within the measure and written duration. Fractional
        # bar coordinates in BSED are rounded to three decimal places.
        can &= np.abs(ref[:, 4, None] - est[:, 4]) < 0.002
        can &= ref[:, 5, None] == est[:, 5]
        can &= np.abs(ref[:, 6, None] - est[:, 6]) < 0.002
    match = maximum_bipartite_matching(csr_matrix(can), perm_type="column")
    return np.array([(match >= 0).sum(), len(est), len(ref)], int)


def summarize(tally):
    ok, n, r = map(int, tally)
    return {
        "correct": ok,
        "predicted": n,
        "reference": r,
        "precision": ok / max(n, 1),
        "recall": ok / max(r, 1),
        "f1": 2 * ok / max(n + r, 1),
    }


def rendered(score):
    g = score.grid
    rows = []
    for k, c, n in score.rows():
        if k == PERC:
            continue
        i = np.searchsorted(g.bars, c.a, side="right") - 1
        length = g.bars[i + 1] - g.bars[i]
        rows.append(
            (
                g.time(c.a),
                g.time(c.b),
                n.pitch,
                k,
                (c.a - g.bars[i]) / length,
                int(length // Q) * 100 + g.unit,
                (c.b - c.a) / length,
            )
        )
    return np.array(rows).reshape(-1, 7)


def describe_reference(path):
    notes, rows = reference(path)

    def meter(s):
        a, b = map(int, s.split("/"))
        return a * 100 + b

    symbolic = np.array(
        [
            (
                float(r["start_meas"]) % 1,
                meter(r["time_sig"]),
                float(r["end_meas"]) - float(r["start_meas"]),
            )
            for r in rows
        ]
    )
    return np.column_stack((notes, symbolic))


def evaluate(split, threshold=0.36, double=0.44):
    weights = dict(np.load("weights/sections.npz"))
    baseline = {p.gm: k for k, p in enumerate(PARTS) if k != PERC}
    baseline.update({32: 11, 44: -1, 45: -1, 48: -1, 49: -1})
    by_file = {}
    for path in material(split):
        d = dict(np.load(path))
        e = events(d, weights, threshold, double)
        raw = np.array([(v.start, v.end, v.pitch, v.part) for v in e if v.part != PERC]).reshape(
            -1, 4
        )
        performance = d["base"].copy()
        performance[:, 3] = [baseline.get(p, -1) for p in performance[:, 3]]
        if e:
            score = arrange(e, make_grid(d["beat"], e), d["env"])
            engraving = rendered(score)
        else:
            engraving = np.empty((0, 7))
        ref = describe_reference(path)
        tally = {}
        for name, est in [("baseline", performance), ("decoded", raw), ("engraved", engraving)]:
            for tag, kw in [
                ("pitch50", {"section": False, "tol": 0.05}),
                ("pitch100", {"section": False}),
                ("section100", {}),
                ("release100", {"offset": True}),
            ]:
                tally[name + "_" + tag] = counts(ref, est, **kw).tolist()
        tally["engraved_written"] = counts(ref, engraving, written=True).tolist()
        by_file[path.stem] = tally
    total = {k: summarize(np.sum([x[k] for x in by_file.values()], axis=0)) for k in tally}
    return {
        "split": split,
        "threshold": threshold,
        "double": double,
        "pooled": total,
        "per_recording": by_file,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    args = parser.parse_args()
    res = evaluate(args.split)
    dest = Path("outputs") / (args.split + ".json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(res, indent=2))
    print(json.dumps(res["pooled"], indent=2))


if __name__ == "__main__":
    main()
