"""Train paired mono classifiers on randomized performances, then freeze dev thresholds."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.hammer.evidence import features
from experiments.hammer.network import Hammer, detect, labels, note_array

from .bow_play import BANK
from .duet_data import dump, sha
from .duet_metrics import pair
from .hammer_data import DATA, OUT, SEEDS

METHODS = ("amplitude", "complex")
STEPS = 1800
BATCH = 12
BLOCK = 80
RANDOM = 5679


def inputs():
    files = [
        Path(s)
        for s in (
            "benchmarks/hammer.md",
            "scripts/hammer_fit.py",
            "scripts/hammer_data.py",
            "experiments/duet/concert.py",
            "experiments/duet/players.py",
            "scripts/bow_play.py",
        )
    ]
    files += list(Path("experiments/hammer").glob("*.py")) + list(
        Path("experiments/bow").glob("*.py")
    )
    files.extend(
        [
            BANK,
            DATA / "train.json",
            DATA / "dev.json",
            Path("outputs/bow/envelope.pt"),
            Path("outputs/bow/motions.npz"),
        ]
    )
    return {str(f): sha(f) for f in files}


def examples(role, method, device):
    if role == "test":
        raise ValueError("Training cannot open the test panel")
    meta = json.loads((DATA / (role + ".json")).read_text())
    for seed in SEEDS[role]:
        file = DATA / "examples" / f"{seed}.npz"
        truth = DATA / "answers" / f"{seed}.npy"
        r = meta[str(seed)]
        if sha(file) != r["features"] or sha(truth) != r["labels"]:
            raise ValueError("Training material changed")
        with np.load(file) as data:
            matrix = features(data["z"], method == "complex")
        yield torch.from_numpy(matrix).to(device), np.load(truth)


def score(truth, hits, tolerance=0.1):
    events = note_array(hits)
    return 2 * len(pair(truth, events, tol=tolerance)) / max(1, len(truth) + len(events))


@torch.no_grad()
def posterior(net, x):
    # The loss sees complete ten-frame flanks. Supply silence in feature
    # space at file edges so the convolutions never see a truncated state.
    padded = F.pad(x, (0, 0, 0, 0, 10, 10))
    return net(padded.permute(2, 0, 1)[None]).sigmoid().cpu().numpy()[0, 10:-10]


def fit(method, device):
    torch.manual_seed(RANDOM)
    rng = np.random.default_rng(RANDOM)
    net = Hammer().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=STEPS, pct_start=0.1)
    blocks = []
    targets = []
    starts = []
    count = 0
    for x, truth in examples("train", method, device):
        blocks.append(x)
        targets.append(torch.from_numpy(labels(len(x), truth)))
        starts.append(np.arange(count, count + len(x) - BLOCK + 1))
        count += len(x)
    start = np.concatenate(starts)
    X = torch.cat(blocks)
    Y = torch.cat(targets).to(device)
    del blocks
    weight = torch.tensor(24.0, device=device)
    for i in range(STEPS):
        ids = rng.choice(start, BATCH)[:, None] + np.arange(BLOCK)
        index = torch.from_numpy(ids).to(device)
        x = X[index].permute(0, 3, 1, 2)
        y = Y[index]
        opt.zero_grad(set_to_none=True)
        logits = net(x)
        loss = F.binary_cross_entropy_with_logits(
            logits[:, 10:-10], y[:, 10:-10], pos_weight=weight
        )
        loss.backward()
        opt.step()
        scheduler.step()
        if (i + 1) % 300 == 0:
            print(method, i + 1, loss.item(), flush=True)
    net.eval()
    dev = [(posterior(net, x), truth) for x, truth in examples("dev", method, device)]
    grid = np.r_[np.arange(1, 40) / 40, 0.99, 0.995, 0.999, 0.9995, 0.9999]
    quality = [np.mean([score(truth, detect(p, t)) for p, truth in dev]) for t in grid]
    best = int(np.argmax(quality))
    path = OUT / (method + ".pt")
    torch.save(net.cpu().state_dict(), path)
    return {
        "threshold": grid[best],
        "dev_f1": quality[best],
        "grid": grid.tolist(),
        "curve": quality,
        "model": sha(path),
        "parameters": sum(p.numel() for p in net.parameters()),
    }


def main():
    if OUT.exists() or (DATA / "test.json").exists():
        raise FileExistsError("Keep the original fit")
    settings = inputs()
    OUT.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.monotonic()
    models = {}
    for method in METHODS:
        m = fit(method, device)
        models[method] = m
        print(method, m["dev_f1"], m["threshold"], time.monotonic() - started, flush=True)
    if inputs() != settings:
        raise ValueError("Changed inputs")
    path = OUT / "freeze.json"
    dump(
        path,
        {
            "inputs": settings,
            "models": models,
            "seconds": time.monotonic() - started,
            "steps": STEPS,
            "device": device,
        },
    )
    print("Freeze", sha(path))


if __name__ == "__main__":
    main()
