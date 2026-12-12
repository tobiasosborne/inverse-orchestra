"""Fit an editable console against audio with the generated source tracks held fixed."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .desk import SR, Console
from .tracks import ROOT, SESSIONS
from .wave import Objective, tensor

CUT = 18 * SR


def target(meta):
    if meta["mode"] == "metal":
        path = ROOT / (meta["source"] + ".wav")
        start = 0
    else:
        i, offset = meta["source"].split("-")
        start = round(float(offset) * SR)
        path = Path(f"data/mahler/{i}.mp3")
    x, r = sf.read(path, dtype="float32", start=start, frames=meta["length"], always_2d=True)
    assert r == SR and len(x) == meta["length"]
    return tensor(x.T.copy())


def fit(names, x, loss, simple=False, steps=34):
    desk = Console(names, x.device)
    opt = torch.optim.Adam(desk.parameters(), lr=0.075)
    best = float("inf")
    history = []
    # Store every trial, accepting only improvements. Adam proposes a search
    # direction in dimensionless units. The physical limits stay in force.
    for i in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        measured = loss.losses(desk(x, simple))
        val = float(measured[0].detach())
        if val < best:
            best = val
            best_cfg = desk.export()
        history.append([val, best])
        if i == steps:
            break
        measured[0].backward()
        with torch.no_grad():
            # Scale the Adam step per parameter, including dB and sample delays.
            c = desk.channel.clone()
            b = desk.bus.clone()
            opt.step()
            scale = 1 if i < steps * 0.65 else 0.3
            desk.channel.copy_(c + (desk.channel - c) * desk.scales * scale)
            desk.bus.copy_(b + (desk.bus - b) * desk.bus_scale * scale)
            desk.clamp()
    return best_cfg, history


def run(folder, stage="performance", steps=34):
    start = time.monotonic()
    meta = json.loads((folder / "tracks.json").read_text())
    y = target(meta)
    n = meta["names"]
    x = tensor(np.load(folder / (stage + ".npy")))
    loss = Objective(y[:, :CUT])
    test = Objective(y[:, CUT:])
    rows = {}

    def evaluate(name, pred, cfg=None, hist=None):
        rows[name] = {
            "train": loss.losses(pred[:, :CUT]).detach().tolist(),
            "test": test.losses(pred[:, CUT:]).detach().tolist(),
            "settings": cfg,
            "training_curve": hist,
        }

    evaluate("sum", x.sum(0))
    for name in ["faders", "chain"]:
        simple = name == "faders"
        cfg, hist = fit(n, x[..., :CUT], loss, simple=simple, steps=steps)
        with torch.no_grad():
            desk = Console(n, x.device, cfg)
            pred = desk(x, simple=simple)
            evaluate(name, pred, cfg, hist)
            if not simple:
                stems = desk(x, stems=True)
                err = float((stems.sum(0) - pred).abs().max())
                assert err < 1.0e-4
                sf.write(folder / (stage + "-mix.wav"), pred.T.cpu().numpy(), SR, subtype="FLOAT")
                (folder / (stage + "-settings.json")).write_text(json.dumps(cfg, indent=2))
                rows[name]["recombine_peak_error"] = err
            del desk
    (folder / (stage + "-experiment.json")).write_text(json.dumps(rows, indent=2))
    print(
        folder.name,
        stage,
        round(time.monotonic() - start, 1),
        {k: [round(v[a][0], 5) for a in ("train", "test")] for k, v in rows.items()},
        "peakMB",
        int(torch.cuda.max_memory_allocated() / 1e6),
        flush=True,
    )


def replay(folder, stage, settings, dest):
    x = tensor(np.load(folder / (stage + ".npy")))
    names = json.loads((folder / "tracks.json").read_text())["names"]
    cfg = json.loads(Path(settings).read_text())
    desk = Console(names, x.device, cfg)
    desk.clamp()
    with torch.no_grad():
        out = desk(x)
    sf.write(dest, out.T.cpu().numpy(), SR, subtype="FLOAT")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", nargs="*")
    parser.add_argument("--steps", type=int, default=34)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--stage", choices=["notes", "performance"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.settings:
        if len(args.session) != 1 or not args.output:
            parser.error("Supply one session and --output for replay")
        replay(SESSIONS / args.session[0], args.stage or "performance", args.settings, args.output)
        return
    for folder in (
        [SESSIONS / p for p in args.session] if args.session else sorted(SESSIONS.iterdir())
    ):
        for stage in [args.stage] if args.stage else ["performance", "notes"]:
            run(folder, stage, args.steps)


if __name__ == "__main__":
    main()
