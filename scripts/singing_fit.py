"""Train a small voice-versus-orchestra classifier on a single workstation."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.singing import BINS, FRAMES
from experiments.singing.measure import decision, metrics, tally
from experiments.singing.network import Singer, features, labels, load, probabilities, save

from .duet_data import dump
from .singing_data import HOME


def dataset(root, device, batch):
    keys = sorted(json.loads((root / "study.json").read_text()))
    y = np.empty((len(keys), FRAMES), np.float32)
    feats = []
    for a in range(0, len(keys), batch):
        waves = []
        for i, k in enumerate(keys[a : a + batch], a):
            with np.load(root / "audio" / (k + ".npz"), allow_pickle=False) as row:
                y[i] = row["label"]
                waves.append(row["audio"])
        data = features(torch.from_numpy(np.stack(waves)).to(device))
        feats.append(data.half())
    return torch.cat(feats), y


def loss(logits, y):
    # Score the interpolated melody without pulling silence toward the bottom note.
    score = F.log_softmax(logits.float(), dim=1)
    nll = F.nll_loss(score, y, reduction="none")
    low = torch.where(y > 0, (y - 1).clamp(min=1), y)
    high = torch.where(y > 0, (y + 1).clamp(max=BINS), y)
    adjacent = F.nll_loss(score, low, reduction="none") + F.nll_loss(score, high, reduction="none")
    return (0.74 * nll + 0.13 * adjacent).sum() / torch.sum(y != -100).clamp(min=1)


@torch.no_grad()
def evaluate(model, x, truth, batch):
    model.eval()
    logits = torch.cat([model(row.float()) for row in x.split(batch)])
    v, p = probabilities(logits)
    v, p = v.cpu().numpy(), p.cpu().numpy()
    estimates = decision(v, p, 0.0)
    best = (-1, None, None)
    for t in np.arange(0.15, 0.96, 0.05):
        m = metrics(tally(truth, np.where(v >= t, estimates, 0.0)))
        if m["pitch_f1"] > best[0]:
            best = m["pitch_f1"], round(float(t), 2), m
    return best


def train(root, dest, seals, device, epochs, batch, seed):
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    inputs = [
        Path(__file__),
        "scripts/singing_data.py",
        "benchmarks/singing.md",
        *(Path("experiments/singing") / k for k in ("__init__.py", "network.py", "measure.py")),
    ]
    for key, sig in seals.items():
        inputs.extend(verify_run(Path.cwd(), root / key, sig))
        inputs.extend([root / key / "freeze.json", root / key / "seal.json"])
    target = dest / "singer.npz"
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[target, dest / "report.json"],
        settings={
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "seed": seed,
            "batch": batch,
            "epochs": epochs,
            "device": device,
            "data": seals,
        },
    )
    print("Training input freeze", trial.freeze_digest, flush=True)
    x, y = dataset(root / "train", device, batch)
    val, truth = dataset(root / "dev", device, batch)
    print(
        "Train, development",
        x.shape,
        val.shape,
        "feature seconds",
        round(time.monotonic() - start, 1),
        flush=True,
    )
    ids = labels(torch.from_numpy(y).to(device))
    model = Singer().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00017)
    champion = (-1, None)
    records = []
    for epoch in range(epochs):
        model.train()
        train_error = 0.0
        for index in torch.randperm(len(x), device=device).split(batch):
            values = x[index].float().contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(values)
            error = loss(logits, ids[index])
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            train_error += error.item() * len(index) / len(x)
        scheduler.step()
        score, threshold, stats = evaluate(model, val, truth, batch)
        print(
            epoch + 1,
            round(train_error, 3),
            "pitch",
            round(score, 4),
            "voice",
            round(stats["voicing_f1"], 4),
            "cut",
            threshold,
            "false alarm",
            round(stats["false_alarm"], 4),
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        records.append(
            {"epoch": epoch + 1, "cross_entropy": train_error, "threshold": threshold, **stats}
        )
        if score > champion[0]:
            champion = (score, epoch)
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    winner = records[champion[1]]
    save(model, target, winner["threshold"])
    signature = file_sha256(target)
    replay, gate = load(target, signature, device)
    if gate != winner["threshold"]:
        raise ValueError("Deployment threshold changed")
    for k, tensor in state.items():
        if not torch.equal(tensor, replay.state_dict()[k].cpu()):
            raise ValueError(f"Different fitted coefficients: {k}")
    with torch.no_grad():
        other = replay(val[:2].float())
        torch.testing.assert_close(other, model(val[:2].float()), rtol=0.0002, atol=0.0002)
    dump(
        dest / "report.json",
        {
            "model": signature,
            "best": winner,
            "runs": records,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - start,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        },
    )
    seal = trial.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Model", signature, "seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train_seal")
    p.add_argument("dev_seal")
    p.add_argument("--root", type=Path, default=HOME / "v1")
    p.add_argument("--out", type=Path, default=HOME / "fit")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=158)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    a = p.parse_args()
    train(
        a.root,
        a.out,
        {"train": a.train_seal, "dev": a.dev_seal},
        a.device,
        a.epochs,
        a.batch,
        a.seed,
    )
