"""Better single-bank controls with identical draw schedule to the two-bank run."""

import numpy as np
import torch

from orchestra.corpus import material

from .bounds import CACHE
from .external import paths
from .simulator import DEVICE, SEED, STEPS, Simulator, fit, model, setup


def main():
    setup(SEED)
    sim = Simulator()
    folder = CACHE / "singles"
    folder.mkdir(exist_ok=True, parents=True)
    for seed in range(SEED, SEED + 3):
        nets = {}
        for name in ("tim_paired", "fluid_paired"):
            setup(seed)
            net = model()
            loss = fit(sim, net, name, STEPS, seed=seed)
            nets[name] = net.eval()
            print(seed, name, loss, flush=True)
        for path in material("dev") + material("test") + (paths() if seed == SEED else []):
            z = np.load(CACHE / "probes" / path.name)
            p = torch.tensor(np.load(path)["meta"][:, 2], device=DEVICE, dtype=torch.long)
            x = torch.tensor(z["harmonics"], device=DEVICE)
            with torch.no_grad():
                r = {
                    k: torch.softmax(net(x).masked_fill(~sim.allowed[p], -1.0e4) / 2.0, dim=-1)
                    .cpu()
                    .numpy()
                    for k, net in nets.items()
                }
            np.savez_compressed(folder / f"{seed}-{path.name}", **r)


if __name__ == "__main__":
    main()
