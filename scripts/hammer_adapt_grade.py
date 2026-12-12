"""Verify every estimate before grading the transfer of synthetic pretraining."""

import json

import numpy as np

from experiments.hammer.network import note_array

from .duet_data import GRADING, dump, rows, sha
from .duet_metrics import pair, summary
from .duet_reference import piano
from .duet_round import folder, verify
from .external_duet_grade import paired
from .hammer_adapt import BUDGETS, MODES, REPEATS, merge, settings
from .hammer_real import RESULT


def check():
    verify("test")
    seal = json.loads((RESULT / "seal.json").read_text())
    freeze = RESULT / "freeze.json"
    initial = RESULT / "setup.json"
    frozen = json.loads(freeze.read_text())
    if (
        sha(freeze) != seal["freeze"]
        or sha(initial) != frozen["inputs"]
        or settings() != json.loads(initial.read_text())
    ):
        raise ValueError("Changed fit or model settings")
    for name, r in frozen["fit"].items():
        if sha(RESULT / (name + ".pt")) != r["model"]:
            raise ValueError("Changed model")
    if seal["files"] != {r["sha256"]: sha(RESULT / (r["sha256"] + ".npz")) for r in rows("test")}:
        raise ValueError("Changed predictions")
    return frozen["fit"]


def grade(fit, record):
    key = record["sha256"]
    ref = np.array(piano(GRADING / (record["id"] + "_PF.mid")))
    with np.load(folder("test") / "predictions" / (key + ".npz")) as f:
        native = f["grouped"]

    def compare(events):
        return summary(len(pair(ref, events)), len(events), len(ref))

    scores = {"native": compare(native[native[:, 3] == 0])}
    with np.load(RESULT / (key + ".npz")) as z:
        for name, r in fit.items():
            hits = z[name]
            threshold = r["thresholds"]
            scores[name] = {
                "solo": compare(note_array(hits[hits[:, 2] >= threshold["solo"]])),
                "add": compare(note_array(merge(native, hits, threshold["add"]))),
            }
    return {**record, "scores": scores}


def summarize(entries):
    ids = sorted({r["id"] for r in entries})

    def aggregate(func):
        return {
            key: float(np.mean([func(r["scores"]) for r in entries if r["id"] == key]))
            for key in ids
        }

    base = aggregate(lambda scores: scores["native"]["f1"])
    result = {"native": base}
    print("Native", np.mean(list(base.values())))
    for budget in BUDGETS:
        for task in ("solo", "add"):
            values = {}
            for mode in MODES:
                seeds = {}
                for seed in REPEATS:
                    name = f"{budget}-{mode}-{seed}"
                    seeds[seed] = aggregate(lambda scores, n=name, t=task: scores[n][t]["f1"])
                total = {k: float(np.mean([v[k] for v in seeds.values()])) for k in ids}
                diff = paired(total, base)
                values[mode] = {
                    "seeds": {str(k): v for k, v in seeds.items()},
                    "pieces": total,
                    "mean": float(np.mean(list(total.values()))),
                    "vs_native": diff,
                }
                print(budget, task, mode, round(values[mode]["mean"] * 100, 3), diff["wins"])
            d = paired(values["pretrained"]["pieces"], values["scratch"]["pieces"])
            values["change"] = d
            print("  Pretraining", round(100 * d["delta"], 3), "pp", d["interval"])
            result[budget + "-" + task] = values
    return result


def main():
    fit = check()
    entries = [grade(fit, r) for r in rows("test")]
    result = {
        "status": "development",
        "seal": sha(RESULT / "seal.json"),
        "references": {r["id"]: sha(GRADING / (r["id"] + "_PF.mid")) for r in entries},
        "rows": entries,
        "overall": summarize(entries),
    }
    file = RESULT / "results.json"
    if file.exists() and json.loads(file.read_text()) != result:
        raise ValueError("Grades differ from the first report")
    if not file.exists():
        dump(file, result)
    print("Results", sha(file))


if __name__ == "__main__":
    main()
