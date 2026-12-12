"""Exploratory paired resampling by passage, never by note."""

import json

import numpy as np

from .bounds import OUT


def f1(x):
    return 2 * x[..., 0] / (x[..., 1] + x[..., 2])


def main():
    report = {}
    for split, summ in json.loads((OUT / "rerank.json").read_text()).items():
        items = summ["per_file"]
        groups = sorted({p[:7] for p in items})
        sample = np.random.default_rng(90731).integers(len(groups), size=(10000, len(groups)))
        totals = {
            method: {
                k: np.array(
                    [
                        np.sum(
                            [row[method][k] for p, row in items.items() if p.startswith(g)], axis=0
                        )
                        for g in groups
                    ]
                )
                for k in ["section", "written"]
            }
            for method in ("players", "original", "banks")
        }
        stats = {}
        for other in ["original", "banks"]:
            for key in ["section", "written"]:
                a, b = totals["players"][key], totals[other][key]
                dif = f1(a[sample].sum(1)) - f1(b[sample].sum(1))
                stats[key + "_players-" + other] = {
                    "point": f1(a.sum(0)) - f1(b.sum(0)),
                    "interval": np.quantile(dif, [0.025, 0.975]).tolist(),
                    "by_passage": dict(zip(groups, (f1(a) - f1(b)).tolist())),
                }
        report[split] = stats
    (OUT / "paired.json").write_text(json.dumps(report, indent=2))
    print(report["test"])


if __name__ == "__main__":
    main()
