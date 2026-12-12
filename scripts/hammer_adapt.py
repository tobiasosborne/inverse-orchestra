"""Pair real-only and synthetic-initialized piano learners at fixed real-data budgets."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.hammer.evidence import features
from experiments.hammer.network import Hammer, detect, labels

from .duet_data import DEV, dump, rows, sha
from .duet_reference import piano
from .duet_round import folder, verify
from .hammer_fit import BATCH, BLOCK, posterior, score
from .hammer_real import CACHE, RESULT, read
from .hammer_test import OUT, load

REPEATS = (131, 269, 809)
STEPS = 900
BUDGETS = ("one", "all")
MODES = ("scratch", "pretrained")
GRID = (0.15, 0.35, 0.55, 0.7, 0.8, 0.875, 0.925, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995, 0.9999)


def settings():
    return {
        "script": sha(Path(__file__)),
        "pretraining": sha(OUT / "freeze.json"),
        "partial_cache": sha(CACHE / "inputs.json"),
        "dev_events": sha(folder("dev") / "seal.json"),
        "test_events": sha(folder("test") / "seal.json"),
        "labels": {
            r["id"]: sha(DEV / (r["id"] + "_PF.mid"))
            for role in ("train", "dev")
            for r in rows(role)
        },
    }


def training(budget, device):
    ids = rows("train")
    if budget == "one":
        ids = [r for r in ids if r["id"] == min(v["id"] for v in ids)]
    blocks = []
    targets = []
    starts = []
    count = 0
    for r in ids:
        x = features(read(r["sha256"]), True)
        y = labels(len(x), piano(DEV / (r["id"] + "_PF.mid")))
        blocks.append(x)
        targets.append(y)
        starts.append(np.arange(count, count + len(x) - BLOCK + 1))
        count += len(x)
    return (
        torch.from_numpy(np.concatenate(blocks)).to(device),
        torch.from_numpy(np.concatenate(targets)).to(device),
        np.concatenate(starts),
    )


def fit(data, state, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Hammer()
    if state is not None:
        net.load_state_dict(state)
    net.to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=STEPS, pct_start=0.1)
    x, y, start = data
    weight = torch.tensor(24.0, device=device)
    for _ in range(STEPS):
        ids = rng.choice(start, BATCH)[:, None] + np.arange(BLOCK)
        index = torch.from_numpy(ids).to(device)
        opt.zero_grad(set_to_none=True)
        logits = net(x[index].permute(0, 3, 1, 2))
        loss = F.binary_cross_entropy_with_logits(
            logits[:, 10:-10], y[index][:, 10:-10], pos_weight=weight
        )
        loss.backward()
        opt.step()
        scheduler.step()
    return net.eval().cpu()


def candidates(net, x, device):
    # Fully convolutional, so each clip takes one forward pass.
    p = posterior(net, x.to(device))
    return detect(p, min(GRID))


def additions(native, hits):
    existing = native[native[:, 3] == 0]
    together = abs(hits[:, 0, None] - existing[:, 0]) <= 0.10
    same = hits[:, 1, None] == existing[:, 2]
    return hits[~(together & same).any(1)]


def merge(native, hits, threshold):
    base = native[native[:, 3] == 0]
    new = additions(native, hits[hits[:, 2] >= threshold])
    existing = np.column_stack([base[:, 0], base[:, 2], np.ones(len(base))])
    return np.vstack([existing, new])


def select(entries):
    # Thresholds serve two different applications. Include the option of abstaining.
    scores = []
    for threshold in (*GRID, 1.01):
        isolated = []
        combined = []
        for truth, native, hits in entries:
            isolated.append(score(truth, hits[hits[:, 2] >= threshold]))
            combined.append(score(truth, merge(native, hits, threshold)))
        scores.append((threshold, np.mean(isolated), np.mean(combined)))
    return {
        name: max(scores, key=lambda r, i=i: (r[i], r[0]))[0]
        for i, name in enumerate(("solo", "add"), 1)
    }


def run():
    verify("dev")
    verify("test")
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = load()["complex"][0].state_dict()
    RESULT.mkdir(exist_ok=False)
    initial = settings()
    dump(RESULT / "setup.json", initial)
    nets = {}
    for budget in BUDGETS:
        data = training(budget, device)
        for seed in REPEATS:
            for mode in MODES:
                name = f"{budget}-{mode}-{seed}"
                net = fit(data, state if mode == "pretrained" else None, seed, device)
                file = RESULT / (name + ".pt")
                torch.save(net.state_dict(), file)
                nets[name] = net.to(device, memory_format=torch.channels_last)
                print(name, sha(file)[:10], flush=True)
        del data
    dev = {name: [] for name in nets}
    for r in rows("dev"):
        key = r["sha256"]
        x = torch.from_numpy(features(read(key), True)).to(device)
        with np.load(folder("dev") / "predictions" / (key + ".npz")) as z:
            native = z["grouped"]
        truth = np.asarray(piano(DEV / (r["id"] + "_PF.mid")))
        for name, net in nets.items():
            dev[name].append((truth, native, candidates(net, x, device)))
    decisions = {
        name: {"thresholds": select(dev[name]), "model": sha(RESULT / (name + ".pt"))}
        for name in nets
    }
    freeze = RESULT / "freeze.json"
    dump(freeze, {"fit": decisions, "inputs": sha(RESULT / "setup.json")})
    print("Freeze", sha(freeze), flush=True)
    files = {}
    for key in sorted(r["sha256"] for r in rows("test")):
        x = torch.from_numpy(features(read(key), True)).to(device)
        f = RESULT / (key + ".npz")
        np.savez_compressed(f, **{name: candidates(net, x, device) for name, net in nets.items()})
        files[key] = sha(f)
    if initial != settings():
        raise ValueError("Inputs changed")
    dump(RESULT / "seal.json", {"freeze": sha(freeze), "files": files})
    print("Seal", sha(RESULT / "seal.json"))


if __name__ == "__main__":
    run()
