"""Fit section heads to the original synthetic exercises, choosing thresholds on different themes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.selfplay.front import fixed, recover, sources
from experiments.selfplay.head import design, probability, relabel, retune, thresholded
from experiments.selfplay.listener import VERSION, features
from experiments.selfplay.measure import labels, pairs, score
from experiments.selfplay.palette import templates
from experiments.selfplay.studio import BANKS, HOME
from experiments.selfplay.train import fit

MATERIAL = (
    (
        "learn",
        "front",
        "8e04e2ff533f259e9971437752e05a7193c058faa8f46d032fffce9a1b08819a",
        "a897f1ab183e240dc9aa751945d246a17d37a0730b3152902bcb8b978b983647",
    ),
    (
        "double",
        "front-double",
        "b49aa5456ed4b895185c6894397694512ba5f8b7c53afe48058904a4941abaeb",
        "29dabb65b3803684d009c30a48c3d7ddccb31722f758ef0d014f2f636c9997a6",
    ),
)
PRIMARY = ("numeric", "stereo", "templates")
HEADS = {
    "pooled": PRIMARY,
    "one": PRIMARY,
    "two": PRIMARY,
    "doubled": PRIMARY,
    "numeric": ("numeric",),
    "mono_features": ("numeric", "templates"),
    "spatial": ("numeric", "stereo"),
    "motion": (*PRIMARY, "motion"),
}
GRID = np.arange(4, 23) / 40
SEEDS = (0, 1, 2)
DEST = HOME / "model"


def inputs():
    files = []
    jobs = []
    for base, directory, music, seal in MATERIAL:
        for folder, digest in ((HOME / base, music), (HOME / directory, seal)):
            verify_run(Path.cwd(), folder, digest)
            files.append(folder / "seal.json")
        for r in json.loads((HOME / base / "examples.json").read_text()):
            for studio, key in r["audio"].items():
                jobs.append(
                    (
                        HOME / base / "audio" / (key + ".wav"),
                        HOME / directory / (key + ".npz"),
                        {
                            "work": r["work"],
                            "studio": studio,
                            "fit": r["fit"],
                            "supplement": base == "double",
                            "ref": np.asarray(r["labels"], float),
                        },
                    )
                )
    return files, jobs


def extract(job):
    wave, front, row, bank = job
    e, env, drums = recover(front)
    return {
        **row,
        "features": features(wave, e, bank),
        "labels": labels(row["ref"], e),
        "e": e,
        "env": env,
        "drums": drums,
    }


def fit_one(job):
    name, columns, train = job
    torch.set_num_threads(1)
    return name, fit(train, columns, seeds=SEEDS)


def select_cut(dev, decode):
    def evaluate(c):
        values = []
        for i, r in enumerate(dev):
            guesses = decode(i, c)
            n = len(pairs(r["ref"], guesses))
            values.append(2 * n / max(1, len(r["ref"]) + len(guesses)))
        return float(np.mean(values))

    return float(max(GRID, key=evaluate))


def calibrate(rows, bank, out, workers):
    dev = [r for r in rows if not r["fit"]]
    report = {}

    def add(name, predictions):
        panels = [score(r["ref"], p) for r, p in zip(dev, predictions, strict=True)]
        report[name] = {
            "takes": panels,
            "mean": float(np.mean([row["section"]["f1"] for row in panels])),
        }
        print(name, round(report[name]["mean"], 4), flush=True)

    before = [fixed(r["e"], r["env"], r["drums"]) for r in dev]
    add("single", before)

    def adjust(i, t):
        r = dev[i]
        return retune(r["e"], t, r["drums"])

    cut = select_cut(dev, adjust)
    add("cut", [adjust(i, cut) for i in range(len(dev))])
    specs = {"version": VERSION, "cut": cut, "heads": {}}
    data = {"palette": bank}
    jobs = []
    for name, columns in HEADS.items():
        subset = [
            r
            for r in rows
            if r["fit"]
            and (not r["supplement"] or name == "doubled")
            and (name not in ("one", "two") or r["studio"] == {"one": "near", "two": "far"}[name])
        ]
        jobs.append((name, columns, subset))
    with ProcessPoolExecutor(workers) as pool:
        for name, state in pool.map(fit_one, jobs):
            columns = HEADS[name]
            outputs = [probability(design(r["features"], columns), state) for r in dev]

            def decode(i, t, outputs=outputs):
                r = dev[i]
                return thresholded(r["e"], outputs[i], t, r["drums"])

            threshold = select_cut(dev, decode)
            add(name, [decode(i, threshold) for i in range(len(dev))])
            if name == "pooled":
                add(
                    "replace",
                    [
                        relabel(r["e"], old, p)
                        for r, old, p in zip(dev, before, outputs, strict=True)
                    ],
                )
            specs["heads"][name] = {"cut": threshold, "inputs": list(columns)}
            data.update({name + "_" + k: v for k, v in state.items()})
    with (out / "listener.npz").open("xb") as f:
        np.savez_compressed(f, spec=json.dumps(specs, sort_keys=True), **data)
    with (out / "dev.json").open("x") as f:
        json.dump(
            {"scores": report, "order": [(r["work"], r["studio"]) for r in dev], "settings": specs},
            f,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )


def run(dest, workers):
    sources_list, jobs = inputs()
    records = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            Path(__file__),
            *sources_list,
            *sources(),
            "benchmarks/selfplay.md",
            *BANKS,
            *[
                p
                for package in (
                    "experiments/library",
                    "experiments/cantabile",
                    "experiments/colours",
                )
                for p in Path(package).glob("*.py")
            ],
            *[
                Path("experiments/selfplay") / (k + ".py")
                for k in (
                    "studio",
                    "listener",
                    "head",
                    "train",
                    "measure",
                    "palette",
                    "acoustic",
                    "motion",
                )
            ],
        ],
        outputs=[dest / "listener.npz", dest / "dev.json"],
        settings={
            "heads": HEADS,
            "seeds": SEEDS,
            "grid": list(GRID),
            "epochs": 18,
            "studies": MATERIAL,
        },
    )
    bank = templates()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(extract, [(*job, bank) for job in jobs], chunksize=2))
    calibrate(rows, bank, dest, workers)
    inputs()
    digest = records.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Listener", file_sha256(dest / "listener.npz"), "seal", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    args = parser.parse_args()
    run(args.out, args.workers)
