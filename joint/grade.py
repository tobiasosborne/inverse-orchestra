"""One-way grading. The inference process runs and exits before loading reference notes."""

import json
from pathlib import Path

import numpy as np

from orchestra.grade import counts, describe_reference, summarize

from .observations import OUT, material


def evaluate(split, directory=OUT):
    files = {}
    for wav, p in material(split):
        folder = directory / split / p.stem
        scores = np.load(folder / "predictions.npz")
        ref = describe_reference(p)
        row = {}
        for name in ("baseline", "proposal", "pre_pcm", "quarter", "final"):
            v = scores[name]
            row[name] = {
                k: counts(ref, v, **kw).tolist()
                for k, kw in [
                    ("pitch", {"section": False}),
                    ("section", {}),
                    ("release", {"offset": True}),
                    ("written", {"written": True}),
                ]
            }
        files[p.stem] = row
    stages = next(iter(files.values()))
    total = {
        k: {m: summarize(np.sum([x[k][m] for x in files.values()], 0)) for m in r}
        for k, r in stages.items()
    }
    for k, r in total.items():
        print(split, k, [(m, s["correct"], round(s["f1"], 5)) for m, s in r.items()])
    group = sorted({n[:7] for n in files})
    draw = np.random.default_rng(451).integers(len(group), size=(10000, len(group)))

    def f1(a):
        return 2 * a[..., 0] / np.maximum(1, a[..., 1] + a[..., 2])

    effects = {}
    for ref_stage in ("baseline", "pre_pcm"):
        effects[ref_stage] = {}
        for m in total["final"]:
            a, b = [
                np.array(
                    [
                        np.sum([r[k][m] for n, r in files.items() if n.startswith(g)], 0)
                        for g in group
                    ]
                )
                for k in ("final", ref_stage)
            ]
            delta = f1(a[draw].sum(1)) - f1(b[draw].sum(1))
            effects[ref_stage][m] = {
                "per_passage": dict(zip(group, (f1(a) - f1(b)).tolist())),
                "interval": np.quantile(delta, [0.025, 0.975]).tolist(),
            }
    saved = Path("outputs") / (split + ".json")
    if saved.is_file():
        old = json.loads(saved.read_text())["pooled"]["engraved_written"]
        if total["baseline"]["written"] != old:
            raise ValueError("Frozen comparator changed")
    result = {"pooled": total, "deltas": effects, "files": files}
    (directory / f"{split}.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import sys

    for s in sys.argv[1:] or ["dev", "test"]:
        evaluate(s)
