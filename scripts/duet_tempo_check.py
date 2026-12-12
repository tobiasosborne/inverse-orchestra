"""Post-test diagnostics for pulse sensitivity, kept outside the fixed results."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import expit, logit

from experiments.duet.score import arrange
from experiments.duet.write import write

from .duet_data import CACHE, DEV, GRADING, OUT, dump, rows
from .duet_round import folder
from .duet_tempo import MULTI
from .duet_written import written


def alternatives(curves):
    # Test the original clock decoder with two changes to the evidence.
    # Average beat support over seven different playback speeds, or require
    # a stronger posterior to justify the extra bar line.
    mean = logit(np.mean(expit(curves), axis=0).clip(1e-5, 1 - 1e-5))
    strict = curves[3].astype(float) - np.array([[0.4], [2.5]])
    return {"seven_speeds": mean, "bar_penalty": strict}


def evaluate(job):
    role, r = job
    root = folder(role)
    k = r["sha256"]
    with np.load(CACHE / (k + ".npz")) as f:
        d = dict(f)
    with np.load(root / "predictions" / (k + ".npz")) as f:
        events = f["fusion"]
    with np.load(MULTI / (k + ".npz")) as f:
        if str(f["sha256"]) != k:
            raise ValueError("Mismatched audio")
        readings = alternatives(f["curves"])
    item = {"id": r["id"], "room": r["room"]}
    ref = (DEV if role == "dev" else GRADING) / (r["id"] + ".musicxml")
    item["initial"] = written(ref, root / "notation" / k / "score.musicxml")
    for name, evidence in readings.items():
        draft = arrange(d | {"beat": evidence}, events)
        dest = OUT.parent / "tempo-review" / name / (k + ".musicxml")
        dest.parent.mkdir(parents=True, exist_ok=True)
        write(draft, dest)
        item[name] = written(ref, dest)
    return item


def main():
    report = {}
    with ProcessPoolExecutor(6) as pool:
        for role in ("dev", "test"):
            results = list(pool.map(evaluate, [(role, r) for r in rows(role)]))
            report[role] = results
            for k in ("initial", "seven_speeds", "bar_penalty"):
                print(
                    role,
                    k,
                    round(np.mean([r[k]["written"]["f1"] for r in results]), 5),
                    sum(r[k]["meter"] for r in results),
                    sum(r[k]["grid"] for r in results),
                    flush=True,
                )
    dump(OUT.parent / "tempo-review" / "results.json", report)


if __name__ == "__main__":
    main()
