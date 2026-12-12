"""Positive control. A hidden virtual desk mixes the synthetic tracks, then a
new desk fits the first 18 s, without ever seeing the settings."""

import json

import numpy as np
import torch

from .desk import Console
from .mix import CUT, fit
from .tracks import SESSIONS
from .wave import DEVICE, Objective, tensor


def test_chain(folder, seed):
    meta = json.loads((folder / "tracks.json").read_text())
    names = meta["names"]
    x = tensor(np.load(folder / "performance.npy"))
    rng = np.random.default_rng(seed)
    oracle = Console(names, DEVICE)
    with torch.no_grad():
        oracle.channel.add_(tensor(rng.normal(size=oracle.channel.shape)) * 0.67 * oracle.scales)
        oracle.bus.add_(tensor(rng.normal(size=oracle.bus.shape)) * 0.44 * oracle.bus_scale)
        oracle.channel[:, 17] += 0.12
        oracle.channel[:, 18] += 0.05
        oracle.channel[:, 7] += 0.10
        oracle.channel[:, 5] += 0.15
        oracle.bus[6] += 0.22
        oracle.clamp()
        target = oracle(x)
    train = Objective(target[:, :CUT])
    verify = Objective(target[:, CUT:])
    results = {"known": oracle.export(), "input": verify.losses(x[..., CUT:].sum(0)).tolist()}
    for mode in ("faders", "chain"):
        simple = mode == "faders"
        cfg, history = fit(names, x[..., :CUT], train, simple, steps=80)
        with torch.no_grad():
            desk = Console(names, DEVICE, cfg)
            pred = desk(x, simple=simple)
            results[mode] = {
                "measured": verify.losses(pred[:, CUT:]).tolist(),
                "settings": cfg,
                "trajectory": history,
            }
    print(
        folder.name,
        results["input"][0],
        results["faders"]["measured"][0],
        results["chain"]["measured"][0],
        flush=True,
    )
    (folder / "recovery.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(3)
    for i, folder in enumerate(sorted(p for p in SESSIONS.iterdir() if p.is_dir())):
        test_chain(folder, 7567 + i)
