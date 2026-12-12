"""Fit matched graph listeners with and without waveform observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from experiments.polyphony.graph import Listener, encode, normalize, tensors
from experiments.provenance import begin_run, file_sha256, verify_run
from orchestra.corpus import ANNOTATIONS
from scripts.polyphony_prepare import OBS, variants
from scripts.polyphony_priors import ROOT, panel
from scripts.polyphony_trees import examples

GRAPH = ROOT / "graph"
SEEDS = (410, 411, 412, 413)
EPOCHS = 14


def prepare(physical):
    data = [(encode(o, physical), torch.tensor(y, dtype=torch.float32)) for _, o, y in examples()]
    stats = normalize([x for x, _ in data])
    return stats, [(tensors(v, stats), y) for v, y in data]


def fit(job):
    physical, seed = job
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    stats, data = INPUTS[physical]
    net = Listener(len(stats["a"]), len(stats["c"]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.08)
    for epoch in range(EPOCHS):
        for i in torch.randperm(len(data)):
            inputs, y = data[int(i)]
            vote, twice, attack, initial = net(*inputs)
            positive = (y > 0).float()
            allowed = inputs[3]
            valid = allowed & (y > 0)
            loss = (
                bce(vote[allowed], positive[allowed])
                + 0.3 * bce(initial[allowed], positive[allowed])
                + 0.12 * bce(attack, positive.max(1).values)
            )
            if valid.any():
                loss = loss + 0.10 * bce(twice[valid], (y[valid] > 1).float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if epoch == EPOCHS - 4:
            opt.param_groups[0]["lr"] = 0.00085
    print("fit", physical, seed, flush=True)
    return {k: v.detach().numpy() for k, v in net.state_dict().items()}


def main():
    global INPUTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation_seal")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    verify_run(Path.cwd(), OBS, args.observation_seal)
    files = [
        OBS / "seal.json",
        Path(__file__),
        "experiments/polyphony/trees.py",
        "experiments/polyphony/match.py",
        "experiments/polyphony/graph.py",
        "scripts/polyphony_trees.py",
    ]
    for p in panel("train"):
        files.extend([ANNOTATIONS / (p.stem + ".csv"), *variants(p)])
    paths = {True: GRAPH / "acoustic.npz", False: GRAPH / "detector.npz"}
    frozen = begin_run(
        Path.cwd(),
        GRAPH,
        inputs=files,
        outputs=paths.values(),
        settings={"observations": args.observation_seal, "seeds": SEEDS, "epochs": EPOCHS},
    )
    torch.set_num_threads(1)
    INPUTS = {k: prepare(k) for k in paths}
    print("training", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(k, seed) for seed in SEEDS for k in paths]
        results = list(pool.map(fit, jobs))
    for k, out in paths.items():
        ensemble = [r for (kind, _), r in zip(jobs, results, strict=True) if k == kind]
        weights = {name: np.stack([r[name] for r in ensemble]) for name in ensemble[0]}
        np.savez_compressed(out, **INPUTS[k][0], **weights)
        print(out.name, file_sha256(out), flush=True)
    print("seal", frozen.seal())


if __name__ == "__main__":
    main()
