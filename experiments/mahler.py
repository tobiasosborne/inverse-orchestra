"""Fit movement-specific synthetic probes and save experimental note decisions.
This pass never reads the MIDI realizations, original score or benchmark annotations.
"""

from pathlib import Path

import numpy as np
import torch

from orchestra.corpus import material
from orchestra.evidence import decode_events, features

from .bounds import CACHE
from .calibrate import corrections, template_table, transfer
from .fusion import load, scores
from .probe import WAV, load_models, load_wave, probes
from .simulator import DEVICE, SEED, Simulator, adapt, setup

ROOT = CACHE / "mahler"


def main():
    setup(SEED)
    nets = load_models()
    sim = Simulator()
    orig = sim.samples
    table = template_table(sim)
    ROOT.mkdir(exist_ok=True, parents=True)
    for i in range(1, 6):
        path = Path(f"runs/mahler/{i}.npz")
        d = dict(np.load(path))
        audio = load_wave(f"data/mahler/{i}.mp3")
        other = load_wave(WAV / (material("train")[i * 5].stem + ".wav"))
        sim.samples = orig
        f = probes(sim, nets, audio, d["meta"], other)
        gain = corrections(d, f, sim, table)
        sim.samples = transfer(sim, orig, gain)
        tuned = adapt(sim, nets["room"], audio.mean(1))
        x = torch.tensor(f["harmonics"], device=DEVICE)
        p = torch.tensor(d["meta"][:, 2], device=DEVICE).long()
        with torch.no_grad():
            logits = tuned(x).masked_fill(~sim.allowed[p], -1.0e4)
            adapted = torch.softmax(logits / 2.0, dim=-1).cpu().numpy()
        a = {"harmonic_correction": gain.cpu().numpy(), "adapted_probs": adapted}
        base = features(d)
        for name in ("original", "control", "room", "other", "self", "tuned", "combined"):
            head = "self" if name == "tuned" else name
            aux = {**f, "self": adapted} if name == "tuned" else f
            ev = decode_events(d, *scores(d, aux, load(head), head, base))
            a[name] = np.array([(e.start, e.end, e.pitch, e.part) for e in ev])
        np.savez_compressed(ROOT / f"{i}.npz", **a)
        print(i, {k: len(v) for k, v in a.items()}, flush=True)


if __name__ == "__main__":
    main()
