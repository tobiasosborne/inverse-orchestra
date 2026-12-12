"""Replicate the synthetic ablations with paired initialization across conditions."""

import numpy as np
import torch

from orchestra.corpus import material

from .bounds import CACHE
from .probe import WAV, load_wave
from .simulator import BASES, DEVICE, SEED, STEPS, Simulator, adapt, fit, model, setup


def repeat(seed):
    setup(seed)
    nets = {}
    sim = Simulator()
    folder = CACHE / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    for name in BASES:
        setup(seed)
        net = model()
        loss = fit(sim, net, name, STEPS, seed=seed)
        torch.save(net.state_dict(), folder / f"{name}.pt")
        nets[name] = net.eval()
        print(seed, name, loss, flush=True)
    for path in material("dev") + material("test"):
        p = dict(np.load(CACHE / "probes" / path.name))
        pitches = torch.tensor(np.load(path)["meta"][:, 2], device=DEVICE, dtype=torch.long)
        x = torch.tensor(p["harmonics"], device=DEVICE)
        bg = load_wave(WAV / (str(p["control"]) + ".wav")).mean(1)
        own = load_wave(WAV / (path.stem + ".wav")).mean(1)
        conditions = {
            **nets,
            "other": adapt(sim, nets["room"], bg),
            "self": adapt(sim, nets["room"], own),
        }
        with torch.no_grad():
            result = {
                k: torch.softmax(net(x).masked_fill(~sim.allowed[pitches], -1.0e4) / 2.0, dim=-1)
                .cpu()
                .numpy()
                for k, net in conditions.items()
            }
        np.savez_compressed(folder / path.name, **result)
    print("done", seed, flush=True)


if __name__ == "__main__":
    for s in (SEED + 1, SEED + 2):
        repeat(s)
