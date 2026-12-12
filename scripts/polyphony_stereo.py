"""Control with the same graph steps and no downmix augmentation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.polyphony import graph
from experiments.provenance import begin_run, verify_run
from orchestra.corpus import ANNOTATIONS
from scripts import polyphony_graph as trainer
from scripts.polyphony_prepare import OBS, variants
from scripts.polyphony_priors import ROOT, panel
from scripts.polyphony_trees import examples

STEREO = ROOT / "stereo"


def prepare(physical):
    rows = [
        (graph.encode(o, physical), torch.tensor(y, dtype=torch.float32))
        for mono, o, y in examples()
        if not mono
    ]
    stats = graph.normalize([v for v, y in rows])
    # Each example still appears twice, once in each position of the pair.
    return stats, [item for v, y in rows for item in [(graph.tensors(v, stats), y)] * 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation_seal")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    verify_run(Path.cwd(), OBS, args.observation_seal)
    files = [
        OBS / "seal.json",
        Path(__file__),
        "experiments/polyphony/trees.py",
        "experiments/polyphony/graph.py",
        "scripts/polyphony_graph.py",
        "scripts/polyphony_trees.py",
        "experiments/polyphony/match.py",
    ]
    for p in panel("train"):
        files.extend([ANNOTATIONS / (p.stem + ".csv"), *variants(p)])
    paths = {True: STEREO / "acoustic.npz", False: STEREO / "detector.npz"}
    frozen = begin_run(
        Path.cwd(),
        STEREO,
        inputs=files,
        outputs=paths.values(),
        settings={
            "observations": args.observation_seal,
            "seeds": trainer.SEEDS,
            "epochs": trainer.EPOCHS,
        },
    )
    torch.set_num_threads(1)
    trainer.INPUTS = {k: prepare(k) for k in paths}
    jobs = [(k, seed) for seed in trainer.SEEDS for k in paths]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(trainer.fit, jobs))
    for k, out in paths.items():
        ensemble = [r for (kind, _), r in zip(jobs, results, strict=True) if k == kind]
        weights = {name: np.stack([r[name] for r in ensemble]) for name in ensemble[0]}
        np.savez_compressed(out, **trainer.INPUTS[k][0], **weights)
    print("seal", frozen.seal())


if __name__ == "__main__":
    main()
