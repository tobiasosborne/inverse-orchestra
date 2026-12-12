"""Measure synthesis timbre changes against background-only and misassigned controls."""

import json

import numpy as np

from orchestra.corpus import material, reference
from orchestra.train import targets

from .bounds import CACHE, OUT
from .evaluate import candidate_stats
from .external import paths
from .external import reference as phref
from .simulator import SEED


def evaluate(split):
    external = split == "external"
    runs = 1 if external else 3
    labels = paths() if external else material(split)
    results = {}
    for path in labels:
        d = np.load(path)
        t = np.load(CACHE / "tuned" / path.name)
        ref = phref(path) if external else reference(path)[0]
        y = targets(d["meta"], ref)[:, 1:]
        values = []
        for i in range(runs):
            f = np.load(CACHE / ("probes" if not i else str(SEED + i)) / path.name)
            values.append(
                {
                    name: candidate_stats(y, v)["correct"]
                    for name, v in [
                        ("self", f["self"]),
                        ("permute", t["permute" + str(i)]),
                        ("tuned", t["tuned" + str(i)]),
                    ]
                }
            )
        results[path.stem] = {"total": int((y.sum(1) > 0).sum()), "by_seed": values}
    n = sum(v["total"] for v in results.values())
    top = {}
    for name in ("self", "permute", "tuned"):
        acc = [sum(v["by_seed"][i][name] for v in results.values()) / n for i in range(runs)]
        top[name] = {"accuracy": float(np.mean(acc)), "seeds": acc}
    for name in ("self", "permute"):
        group = {}
        for p, row in results.items():
            key = p if external else p[:7]
            diff = sum(z["tuned"] - z[name] for z in row["by_seed"]) / runs
            group.setdefault(key, np.zeros(2))
            group[key] += np.array([diff, row["total"]])
        u = np.array(list(group.values()))
        boot = u[np.random.default_rng(90731).integers(len(u), size=(10000, len(u)))].sum(1)
        top["tuned-" + name] = {
            "delta": float(u.sum(0)[0] / n),
            "interval": np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]).tolist(),
            "passages_won": int((u[:, 0] > 0).sum()),
        }
    print(split, n, top)
    return {"summary": top, "n": n, "counts": results}


if __name__ == "__main__":
    out = {s: evaluate(s) for s in ("dev", "test", "external")}
    (OUT / "tuning.json").write_text(json.dumps(out, indent=2))
