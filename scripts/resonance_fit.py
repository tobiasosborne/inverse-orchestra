"""Match budgets and architectures when adding physical observations to the detector."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from experiments.provenance import file_manifest, file_sha256, manifest_digest
from experiments.resonance import Detector
from experiments.resonance.readout import MODELS, NAMES, VARIANTS, allowed, features, matrix
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.train import targets
from scripts.resonance_data import MODES, ROOT, cases, load


def training():
    jobs = cases("train")
    paths = [p for p, _ in jobs]
    key = manifest_digest(
        file_manifest(
            Path.cwd(),
            [
                *paths,
                *(ANNOTATIONS / (p.stem + ".csv") for p in paths),
                "scripts/resonance_oof.py",
                "orchestra/train.py",
                "orchestra/evidence.py",
                "orchestra/parts.py",
                "orchestra/corpus.py",
            ],
        )
    )
    parts = []
    labels = []
    for path, donor in jobs:
        with np.load(path) as a, np.load(ROOT / "oof" / path.name) as oof:
            if str(oof["key"]) != key or str(oof["sha256"]) != str(a["sha256"]):
                raise ValueError("Stale out-of-fold predictions")
            order = a["instruments"].tolist()
            timbre = a["prob"][:, [order.index(n) for n in NAMES]]
            d = Detector(oof["real"], oof["prior"], timbre)
            notes = a["meta"]
            truth = targets(notes, reference(path)[0])[:, 1:]
        mask = allowed(notes) & (truth.sum(axis=1) > 0)[:, None]
        evidence = load((path, donor))
        data = [features(evidence[mode], d) for mode in MODES]
        parts.append(
            [np.stack([v[mask] for v in group], axis=1) for group in zip(*data, strict=True)]
        )
        labels.append(truth[mask])
    return [np.concatenate(v) for v in zip(*parts, strict=True)], np.concatenate(labels)


BATCH = 640
EPOCHS = 16
SEEDS = (603, 604, 605, 606)


def fit(kind, parts, y):
    # Every epoch sees each example once. Rotate through the neutral,
    # same-recording and mismatched observations in the same random order.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, base = matrix(parts, kind)
    mean = x.mean(axis=(0, 1))
    scale = x.std(axis=(0, 1)).clip(min=0.025)
    x = torch.from_numpy(np.clip((x - mean) / scale, -4, 4))
    b = torch.from_numpy(base)
    target = torch.from_numpy(y)
    states = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Dropout(0.10),
            nn.Linear(x.shape[-1], 60),
            nn.SiLU(),
            nn.Dropout(0.22),
            nn.Linear(60, 1),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.08)
        for _ in range(EPOCHS):
            for i in torch.randperm(len(x)).split(BATCH):
                mode = torch.randint(len(MODES), i.shape)
                logit = model(x[i, mode])[:, 0] + b[i, mode]
                loss = binary_cross_entropy_with_logits(logit, target[i])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        w1, b1, w2, b2 = [v.detach().numpy() for v in model.parameters()]
        states.append((w1.T, b1, w2[0], b2[0]))
    params = {
        k: np.stack(v)
        for k, v in zip(("w1", "b1", "w2", "b2"), zip(*states, strict=True), strict=True)
    }
    return {"kind": kind, "mean": mean, "scale": scale, **params}


def train(kind):
    parts, y = DATA
    model = fit(kind, parts, y)
    path = MODELS / (kind + ".npz")
    np.savez_compressed(path, **model)
    print(kind, file_sha256(path), flush=True)


def main():
    global DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    DATA = training()
    print("labeled pairs", len(DATA[1]), "positives", DATA[1].sum(), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(train, VARIANTS))


if __name__ == "__main__":
    main()
