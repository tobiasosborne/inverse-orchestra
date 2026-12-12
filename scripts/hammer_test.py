"""Measure both fixed detectors on independent, randomized duet exercises."""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.hammer.evidence import features
from experiments.hammer.network import Hammer, detect, note_array

from .duet_data import dump, sha
from .duet_metrics import pair, summary
from .external_duet_grade import paired
from .hammer_data import DATA, OUT, SEEDS
from .hammer_fit import METHODS, inputs, posterior

RESULT = OUT / "test"


def load():
    settings = json.loads((OUT / "freeze.json").read_text())
    if settings["inputs"] != inputs():
        raise ValueError("Frozen synthesis or training changed")
    result = {}
    for name in METHODS:
        file = OUT / (name + ".pt")
        model = settings["models"][name]
        if sha(file) != model["model"]:
            raise ValueError("Network changed")
        net = Hammer()
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        result[name] = net.eval(), model["threshold"]
    return result


def infer(z, models):
    hits = {}
    for name, (net, threshold) in models.items():
        x = torch.from_numpy(features(z, name == "complex"))
        hits[name] = detect(posterior(net, x), threshold)
    return hits


def predict():
    models = load()
    index = json.loads((DATA / "test.json").read_text())
    if set(index) != {str(seed) for seed in SEEDS["test"]}:
        raise ValueError("Incomplete panel")
    RESULT.mkdir(exist_ok=False)
    files = {}
    for key, r in index.items():
        f = DATA / "examples" / (key + ".npz")
        if sha(f) != r["features"]:
            raise ValueError("Exercise changed")
        with np.load(f) as z:
            p = infer(z["z"], models)
        file = RESULT / (key + ".npz")
        np.savez_compressed(file, **p)
        files[key] = sha(file)
    dump(
        RESULT / "seal.json",
        {
            "panel": sha(DATA / "test.json"),
            "files": files,
            "source": sha(Path(__file__)),
            "models": sha(OUT / "freeze.json"),
        },
    )


def verify():
    seal = json.loads((RESULT / "seal.json").read_text())
    if (
        seal["models"] != sha(OUT / "freeze.json")
        or seal["panel"] != sha(DATA / "test.json")
        or seal["source"] != sha(Path(__file__))
    ):
        raise ValueError("Test source or data changed")
    if seal["files"] != {str(k): sha(RESULT / f"{k}.npz") for k in SEEDS["test"]}:
        raise ValueError("Changed estimates")
    return json.loads((DATA / "test.json").read_text())


def grade():
    rows = {}
    for key, r in verify().items():
        path = DATA / "answers" / (key + ".npy")
        if sha(path) != r["labels"]:
            raise ValueError("Changed answers")
        truth = np.load(path)
        row = rows[key] = {}
        with np.load(RESULT / (key + ".npz")) as z:
            for name in METHODS:
                events = note_array(z[name])
                row[name] = {
                    str(ms): summary(
                        len(pair(truth, events, tol=ms / 1000)), len(events), len(truth)
                    )
                    for ms in (100, 50)
                }
    totals = {}
    for ms in ("100", "50"):
        scores = {name: {k: r[name][ms]["f1"] for k, r in rows.items()} for name in METHODS}
        comparison = paired(scores["complex"], scores["amplitude"])
        comparison["by_exercise"] = comparison.pop("by_work")
        totals[ms] = {
            "paired": comparison,
            **{n: float(np.mean(list(v.values()))) for n, v in scores.items()},
        }
        print(
            ms,
            totals[ms]["amplitude"],
            totals[ms]["complex"],
            comparison["wins"],
            comparison["interval"],
        )
    path = RESULT / "results.json"
    values = {"seal": sha(RESULT / "seal.json"), "rows": rows, "totals": totals}
    if path.exists() and json.loads(path.read_text()) != values:
        raise ValueError("Regrading changed")
    if not path.exists():
        dump(path, values)
    print("Predictions", values["seal"], "grade", sha(path))


if __name__ == "__main__":
    torch.set_num_threads(2)
    if not RESULT.exists():
        predict()
    grade()
