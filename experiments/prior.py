"""Pitch-only and matched bank baselines. Compare on identical recovered candidates."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

from orchestra.corpus import material, reference
from orchestra.parts import PARTS
from orchestra.train import targets

from .bounds import CACHE, OUT
from .external import paths
from .external import reference as phref
from .fusion import SYNTH
from .simulator import SEED


def register():
    c = np.zeros((128, 12))
    for path in material("train"):
        rows = reference(path)[0].astype(int)
        np.add.at(c, (rows[:, 2], rows[:, 3]), 1)
    prior = gaussian_filter1d(c, 3, axis=0) + 0.25
    for i, part in enumerate(PARTS[:12]):
        prior[: part.low, i] = 0
        prior[part.high + 1 :, i] = 0
    return prior / prior.sum(1, keepdims=True).clip(min=1e-8)


def run(split, prior):
    external = split == "external"
    runs = 1 if external else 3
    labels = paths() if external else material(split)
    results = {}
    for path in labels:
        d = np.load(path)
        t = np.load(CACHE / "tuned" / path.name)
        ref = phref(path) if external else reference(path)[0]
        y = targets(d["meta"], ref)[:, 1:]
        yes = np.nonzero(y.sum(1) > 0)[0]
        pi = prior[d["meta"][:, 2].astype(int)]

        def hits(v, y=y, yes=yes):
            return int(y[yes, v[yes].argmax(1)].sum())

        rows = []
        for i in range(runs):
            f = np.load(CACHE / ("probes" if not i else str(SEED + i)) / path.name)
            extra = dict(np.load(CACHE / "singles" / f"{SEED + i}-{path.name}"))
            scores = {k: f[k] for k in SYNTH}
            scores.update(extra)
            scores.update(tuned=t["tuned" + str(i)], permute=t["permute" + str(i)])
            row = {"pitch": hits(pi)}
            for name, q in scores.items():
                row[name] = hits(q)
                row["prior_" + name] = hits(pi * np.sqrt(q))
            rows.append(row)
        results[path.stem] = {"total": len(yes), "seeds": rows}
    n = sum(v["total"] for v in results.values())
    summary = {}
    for k in rows[0]:
        acc = [sum(v["seeds"][i][k] for v in results.values()) / n for i in range(runs)]
        summary[k] = {"accuracy": np.mean(acc), "seeds": acc}
    intervals = {}
    for k, old in [
        ("two", "tim_paired"),
        ("two", "fluid_paired"),
        ("prior_self", "pitch"),
        ("prior_tuned", "pitch"),
        ("prior_other", "pitch"),
        ("prior_tuned", "prior_self"),
    ]:
        group = {}
        for p, row in results.items():
            key = p if external else p[:7]
            diff = sum(z[k] - z[old] for z in row["seeds"]) / runs
            group.setdefault(key, np.zeros(2))
            group[key] += np.array([diff, row["total"]])
        u = np.array(list(group.values()))
        boot = u[np.random.default_rng(90731).integers(len(u), size=(10000, len(u)))].sum(1)
        intervals[k + "-" + old] = {
            "delta": u[:, 0].sum() / n,
            "interval": np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]).tolist(),
            "wins": int((u[:, 0] > 0).sum()),
        }
    print(split, n, {k: round(v["accuracy"] * 100, 2) for k, v in summary.items()})
    return {"summary": summary, "n": n, "counts": results, "effects": intervals}


if __name__ == "__main__":
    prior = register()
    out = {s: run(s, prior) for s in ("dev", "test", "external")}
    (OUT / "prior.json").write_text(json.dumps(out, indent=2))
