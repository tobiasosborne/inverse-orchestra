"""Fit independent singing readers to the released development partition."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.lied.audio import prepare
from experiments.lied.control import CALIBRATION, sources
from experiments.lied.decode import Settings, decode
from experiments.lied.measure import Reference, count, summarize
from experiments.lied.network import Reader, load, save
from experiments.lied.read import posterior
from experiments.lied.train import Passages, loss
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.singing.network import load as original
from scripts.lied_data import DEV, HOME, LEARN, TRAIN

LEARNING_SEAL = "5baaa91ed2611c936e344b188d7f416a3fffbb9c012927f8924b6fd631f09e70"
ROOT = HOME / "fits"
SEEDS = {"a": (743, 0), "b": (353, 1), "c": (882, 2)}
MODES = (*SEEDS, "noctc", "nopiano", "cold", "hu33", "sc06")


def learning_rows():
    verify_run(Path.cwd(), LEARN, LEARNING_SEAL)
    return json.loads((LEARN / "pairs.json").read_text())


def validation(rows):
    for row in rows:
        if row["song"] in DEV:
            x, n = prepare(*sf.read(LEARN / "wav" / (row["wave"] + ".wav"), dtype="float32"))
            ref = Reference.load(LEARN / "csv" / (row["notes"] + ".csv"))
            yield row, ref, x, n


def evaluate(model, dev, device):
    model.eval()
    trials = []
    for row, ref, x, n in dev:
        data = posterior([model], x, n, device)
        pitch, notes = decode(data, Settings())
        trials.append({**row, "counts": count(ref, pitch, notes)})
    scores = summarize(trials)["macro"]
    score = scores["pitch_f1"] + 0.17 * scores["attack_f1"] + 0.1 * scores["hold_f1"]
    return {"objective": score, **scores}


def host(device):
    torch.set_num_threads(3)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def train(root, name, device, epochs=26, batch=16):
    start = time.monotonic()
    host(device)
    rows = learning_rows()
    train_rows = [
        r
        for r in rows
        if r["song"] in TRAIN and (name not in ("hu33", "sc06") or r["performance"].lower() == name)
    ]
    seed, base = SEEDS.get(name, SEEDS["a"])
    initial = sources()[base]
    path = root / name
    target = path / "singer.npz"
    report = path / "history.json"
    frozen = begin_run(
        Path.cwd(),
        path,
        inputs=[
            Path(__file__),
            "scripts/lied_data.py",
            "benchmarks/lied.md",
            LEARN / "seal.json",
            *[
                Path("experiments/lied") / (k + ".py")
                for k in ("audio", "control", "decode", "network", "train", "measure", "read")
            ],
            *Path("experiments/singing").glob("*.py"),
            *([] if name == "cold" else [initial[0], CALIBRATION]),
        ],
        outputs=[target, report],
        settings={
            "learning_seal": LEARNING_SEAL,
            "seed": seed,
            "variant": name,
            "batch": batch,
            "epochs": epochs,
            "device": device,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    )
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    data = Passages(LEARN, train_rows, device)
    dev = list(validation(rows))
    pretrain = None if name == "cold" else original(*initial, "cpu")[0]
    net = Reader(pretrain).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00015)
    print(
        "fit",
        name,
        "seed",
        seed,
        "training songs",
        len(train_rows) // (1 if name in ("hu33", "sc06") else 2),
        flush=True,
    )
    records = []
    best = None
    for epoch in range(epochs):
        net.train()
        errors = []
        for _ in range((data.steps + batch - 1) // batch):
            x, *truth = data.batch(batch, rng, True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                output = net(x)
            objective = loss(
                output,
                truth,
                keyboard_weight=0 if name == "nopiano" else 0.5,
                ctc=0 if name == "noctc" else 0.06,
            )
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            errors.append(float(objective.detach()))
        schedule.step()
        metrics = evaluate(net, dev, device)
        current = {"epoch": epoch + 1, "loss": float(np.mean(errors)), **metrics}
        records.append(current)
        if best is None or current["objective"] > best["objective"]:
            best = current
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(
            epoch + 1,
            round(time.monotonic() - start, 1),
            {k: round(v, 4) for k, v in metrics.items()},
            flush=True,
        )
    net.load_state_dict(state)
    save(net, target)
    digest = file_sha256(target)
    replay = load(target, digest, "cpu")
    if any(not torch.equal(state[k], v) for k, v in replay.state_dict().items()):
        raise ValueError("Saved model differs from the training state")
    verify_run(Path.cwd(), LEARN, LEARNING_SEAL)
    summary = {
        "mode": name,
        "records": records,
        "best": best,
        "sha256": digest,
        "parameters": sum(p.numel() for p in net.parameters()),
        "seconds": time.monotonic() - start,
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else 0,
    }
    with report.open("x") as f:
        json.dump(summary, f, indent=2, sort_keys=True, allow_nan=False)
    seal = frozen.seal()
    verify_run(Path.cwd(), path, seal)
    print("Selected", name, best, "model", digest, "seal", seal, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODES)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    train(args.root, args.name, args.device)


if __name__ == "__main__":
    main()
