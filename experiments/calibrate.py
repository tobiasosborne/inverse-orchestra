"""Fit section-specific harmonic transfer curves to unlabeled audio.

Each template correction is estimated using the original front end only.
No BSED annotation, fitted BSED classifier, or target score is read.
"""

import numpy as np
import torch
import torch.nn.functional as F

from orchestra.corpus import material

from .bounds import CACHE
from .external import paths
from .fusion import NAMES
from .probe import WAV, load_wave
from .simulator import DEVICE, PRE, SEED, SIZE, Simulator, adapt, model, setup


def template_table(sim):
    # Compare like pitches at similar note ages. Average over velocities and fonts.
    lookup = sim.table.permute(1, 2, 0, 3).reshape(12, 128, 6)
    p = sim.key[:, 2]
    attacks = F.pad(sim.samples, (PRE, 0))[:, :SIZE]
    features = torch.cat(
        [sim.featurize(attacks[i : i + 384], p[i : i + 384]) for i in range(0, len(p), 384)]
    )
    env = features[:, :96].reshape(-1, 6, 16)[:, 2:4].mean(1)
    return env[lookup.clamp(min=0)].mean(2)


def corrections(d, probe, sim, lookup):
    x = torch.as_tensor(probe["harmonics"], device=DEVICE)
    env = x[:, :96].reshape(-1, 6, 16)[:, 2:4].mean(1)
    pitch = torch.as_tensor(d["meta"][:, 2], device=DEVICE).long()
    front = d["instruments"].tolist()
    trust = torch.as_tensor(d["prob"][:, [front.index(k) for k in NAMES]], device=DEVICE)
    reliable = torch.as_tensor(d["repair"], device=DEVICE).float()
    # Absolute gain is unidentifiable. Estimate relative log gains, with
    # a robust cap for interference, and shrink to the unmodified library.
    obs = env[:, None, :]
    template = lookup[:, pitch].permute(1, 0, 2)
    visible = sim.visible[pitch, None, :]
    delta = obs - template
    delta = delta - (delta * visible).sum(2, keepdim=True) / visible.sum(2, keepdim=True).clamp(
        min=1
    )
    w = (trust**2 * reliable[:, None] ** 2 * sim.allowed[pitch])[:, :, None] * visible
    return ((w * delta.clamp(-2, 2)).sum(0) / (w.sum(0) + 4.0)).clamp(-1.0, 1.0)


def transfer(sim, unmodified, gain):
    # Linear interpolation over harmonics; magnitude-only shaping. Do not
    # alter f0, attack scheduling, or the choice of background.
    response = torch.empty_like(unmodified)
    for i in range(0, len(unmodified), 512):
        sl = slice(i, i + 512)
        k = sim.key[sl, 1]
        p = sim.key[sl, 2]
        f0 = 440 * 2 ** ((p - 69) / 12)
        h = (sim.freq[None] / f0[:, None] - 1).clamp(0, 14.999)
        left = h.long()
        g = gain[k]
        logs = (1 - (h - left)) * g.gather(1, left) + (h - left) * g.gather(1, left + 1)
        response[sl] = torch.fft.irfft(torch.fft.rfft(unmodified[sl]) * logs.exp())
    return response


def main():
    setup(SEED)
    sim = Simulator()
    orig = sim.samples
    table = template_table(sim)
    folder = CACHE / "tuned"
    folder.mkdir(exist_ok=True, parents=True)
    nets = []
    for seed in range(SEED, SEED + 3):
        prefix = CACHE / str(seed) if seed != SEED else CACHE
        net = model()
        net.load_state_dict(torch.load(prefix / "room.pt", map_location=DEVICE, weights_only=True))
        nets.append(net.eval())
    for path in material("dev") + material("test") + paths():
        ext = path.stem.startswith("ph-")
        wav = path.with_suffix(".wav") if ext else WAV / (path.stem + ".wav")
        d = dict(np.load(path))
        f = dict(np.load(CACHE / "probes" / path.name))
        bg = load_wave(wav).mean(1)
        gain = corrections(d, f, sim, table)
        x = torch.tensor(f["harmonics"], device=DEVICE)
        p = torch.tensor(d["meta"][:, 2], device=DEVICE).long()
        out = {"gain": gain.cpu().numpy()}
        for name, g in [("tuned", gain), ("permute", gain.roll(5, 0))]:
            sim.samples = transfer(sim, orig, g)
            for i, net in enumerate(nets[:1] if ext else nets):
                fitted = adapt(sim, net, bg)
                with torch.no_grad():
                    logits = fitted(x).masked_fill(~sim.allowed[p], -1.0e4)
                    out[name + str(i)] = torch.softmax(logits / 2.0, dim=-1).cpu().numpy()
        np.savez_compressed(folder / path.name, **out)
        print(path.stem, round(float(gain.abs().max()), 3), flush=True)


if __name__ == "__main__":
    main()
