"""One anonymous local model per omitted development composition."""

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.chamber.listening import Listening
from experiments.chamber.model import pack
from experiments.library.play import Library
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.provenance.history import verify_history

from .chamber_data import panels
from .chamber_fit import development, fit_sources, read_beats, train
from .duet_data import dump

DEST = Path("runs/chamber/folds")
SIGNATURE = "942bdf599be5078e50914026c08974a0cc900e7affec9b7f34f87872c3439b40"


def one(job):
    dataset, work, out, portfolio = job
    group = [z for z in dataset if z[0]["work"] != work]
    bank = Library()
    models, donor = train(group, bank)
    with np.load(portfolio / "linear.npz", allow_pickle=False) as classifier:
        parameters = pack(models, donor, classifier["mixed"], bank.digest)
    with out.open("xb") as file:
        np.savez_compressed(file, **parameters)
    return (out.name, file_sha256(out))


def run(dest, workers, signature):
    fit = Path("runs/chamber/fit")
    beats = Path("runs/beating/r3")
    heads = Path("runs/portfolio/heads")
    verify_history(Path.cwd(), fit, signature)
    rows = panels()["dev"]
    targets = {
        w: sorted(r["files"][0]["sha256"] for r in rows if r["work"] == w)
        for w in sorted({r["work"] for r in rows})
    }
    files = [dest / (keys[0] + ".npz") for keys in targets.values()]
    sources = fit_sources(Listening(), sorted(beats.glob("*.npz")), heads)
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=[*sources, Path(__file__), "scripts/chamber_fit.py", fit / "seal.json"],
        outputs=[*files, dest / "models.json"],
        settings={"git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
    )
    dataset = list(development())
    for r, _, d, _ in dataset:
        read_beats(d, r["files"][0]["sha256"], beats)
    assignments = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(dataset, k, p, heads) for k, p in zip(targets, files, strict=True)]
        for keys, (name, digest) in zip(targets.values(), pool.map(one, jobs), strict=True):
            for key in keys:
                assignments[key] = [name, digest]
    dump(dest / "models.json", assignments)
    seal = trial.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Omitted compositions", len(files), "model seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    p.add_argument("--model-seal", default=SIGNATURE)
    args = p.parse_args()
    run(args.out, args.workers, args.model_seal)
