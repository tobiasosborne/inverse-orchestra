"""Fit an anonymous SATB reader on private off-concert development mixtures."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.choir_read.model import (
    CHANNELS,
    KEYS,
    Choir,
    labels,
    load,
    loss,
    observe,
    posterior,
    save,
)
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.singing import FRAMES

from .choir_read_data import BASE, DATASETS
from .duet_data import dump


def sources():
    return [
        Path(p)
        for p in (
            "scripts/duet_data.py",
            "scripts/choir_read_fit.py",
            "experiments/choir_read/__init__.py",
            "experiments/choir_read/model.py",
            "experiments/singing/network.py",
            "experiments/singing/__init__.py",
            "experiments/lied/network.py",
            "experiments/provenance/__init__.py",
        )
    ]


def configure(device):
    torch.set_num_threads(2)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 7.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def dataset(root, dev, batch, mode):
    y = torch.from_numpy(np.load(root / "labels.npy", allow_pickle=False)).to(dev)
    x = np.load(root / "waves.npy", mmap_mode="r", allow_pickle=False)
    data = torch.empty((len(x), CHANNELS, KEYS, FRAMES), dtype=torch.float16, device=dev)
    for i in range(0, len(x), batch):
        samples = torch.from_numpy(x[i : i + batch].copy()).to(dev)
        measured = observe(samples)
        if mode == "short":
            measured[:, 32:] = 0
        data[i : i + batch] = measured.half()
    return data, labels(y)


def feed(x):
    return x.float().contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def evaluate(model, dev, kinds, batch):
    model.eval()
    x, (ids, active, total) = dev
    roles, keys, _counts = (
        torch.cat(part).cpu().numpy()
        for part in zip(*(posterior(model(feed(block))) for block in x.split(batch)), strict=True)
    )
    probability = np.sqrt(keys * (1 - np.prod(1 - roles[:, :, 1:], axis=1)))
    valid = total.cpu().numpy() >= 0
    gold = active.cpu().numpy() > 0
    labels = ids.cpu().numpy()
    readings = roles.argmax(axis=2)
    signal = probability >= 0.28
    results = {}
    for name in sorted(set(kinds)):
        mask = (kinds == name)[:, None] & valid
        est = signal & mask[:, None]
        truth = gold & mask[:, None]
        f1 = 2 * (est & truth).sum() / max(1, est.sum() + truth.sum())
        overlap = mask[:, None] & (readings == labels) & (readings > 0)
        role = (
            2
            * overlap.sum()
            / max(1, ((readings > 0) & mask[:, None]).sum() + ((labels > 0) & mask[:, None]).sum())
        )
        results[name] = {
            "set": float(f1),
            "role": float(role),
            "fraction": float((est.any(1) & mask).sum() / max(1, mask.sum())),
        }
    core = np.mean(
        [
            0.75 * results[k]["set"] + 0.25 * results[k]["role"]
            for k in ("equal", "quiet", "crowd", "unaccompanied")
        ]
    )
    value = core + 0.10 * results["independent"]["set"] - 0.18 * results["orchestra"]["fraction"]
    return float(value), results


def train(args):
    device = args.device
    configure(device)
    torch.manual_seed(args.seed)
    inputs = sources()
    for name, key in (("train", args.train), ("dev", args.dev)):
        folder = args.data / name
        files = verify_run(Path.cwd(), folder, key)
        inputs.extend([folder / "seal.json", *map(Path, files)])
    dest = args.out
    path = dest / "net.npz"
    stamp = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[path, dest / "report.json"],
        settings={k: v for k, v in vars(args).items() if k not in ("data", "out")},
    )
    start = time.monotonic()
    x, y = dataset(args.data / "train", device, args.batch, args.mode)
    dev = dataset(args.data / "dev", device, args.batch, args.mode)
    kinds = np.array([r["kind"] for r in json.loads((args.data / "dev/cases.json").read_text())])
    model = Choir().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00015)
    best = -np.inf
    records = []
    print(
        "Examples",
        len(x),
        len(kinds),
        "parameters",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for index in torch.randperm(len(x), device=device).split(args.batch):
            values = feed(x[index])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(values)
            error = loss(logits, [v[index] for v in y])
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            train_loss += error.item() * len(index) / len(x)
        scheduler.step()
        score, metrics = evaluate(model, dev, kinds, args.batch)
        records.append({"epoch": epoch + 1, "score": score, "loss": train_loss, "metrics": metrics})
        print(
            epoch + 1,
            round(train_loss, 3),
            round(score, 4),
            *[
                round(metrics[k]["set"], 3)
                for k in ("equal", "quiet", "crowd", "unaccompanied", "independent")
            ],
            "neg",
            round(metrics["orchestra"]["fraction"], 4),
            "time",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if score > best:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = score
            chosen = epoch + 1
    model.load_state_dict(state)
    save(model, path)
    replay = load(path, file_sha256(path), device)
    with torch.no_grad():
        test = feed(dev[0][:3])
        for a, b in zip(replay(test), model(test), strict=True):
            torch.testing.assert_close(a, b, rtol=0.0002, atol=0.0002)
    peak = torch.cuda.max_memory_reserved() if device == "cuda" else 0
    dump(
        dest / "report.json",
        {
            "selected": chosen,
            "records": records,
            "elapsed": time.monotonic() - start,
            "peak_bytes": peak,
        },
    )
    h = stamp.seal()
    verify_run(Path.cwd(), dest, h)
    print("Selected", chosen, "peak MiB", round(peak / 2**20), "seal", h, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train")
    p.add_argument("dev")
    p.add_argument("--data", type=Path, default=DATASETS)
    p.add_argument("--out", type=Path, default=BASE / "fit")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--epochs", type=int, default=26)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--mode", choices=("full", "short"), default="full")
    train(p.parse_args())
