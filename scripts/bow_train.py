"""Train a newly initialized violin model from the eight isolated calibration tracks."""

import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from experiments.bow.network import Envelope, losses, predict, samples

from .bow_phrase import OUT, ROOT
from .duet_data import dump, sha, split

SEED = 3209
STEPS = 4800
BATCH = 512


def data(role):
    tracks = {}
    for i in range(1, 21):
        if split(i) == role:
            with np.load(ROOT / "frames" / f"{i:02d}.npz") as f:
                tracks[i] = f["frames"]
    return tracks


def motion(tracks):
    """Keep note-relative pitch and expression curves without audio or phrase order."""
    curves = []
    metadata = []
    for values in tracks.values():
        for i in np.unique(values[:, 0]):
            note = values[values[:, 0] == i]
            center = note[len(note) // 5 : len(note) - len(note) // 5]
            if np.mean(center[:, 6]) < 0.74 or np.median(center[:, 5]) < -12:
                continue
            t = note[:, 2] + note[:, 3]
            amp = np.median(center[:, 5])
            bend = gaussian_filter1d(note[:, 4], 0.85)
            level = gaussian_filter1d(note[:, 5], 1.0) - amp
            if np.max(abs(np.diff(bend))) > 40:
                continue
            curves.append(np.column_stack([bend.clip(-85, 92), level.clip(-24, 7)]))
            metadata.append([note[0, 1], np.median(t), amp])
    order = np.random.default_rng(SEED).permutation(len(curves))
    meta = np.array(metadata, dtype=np.float32)[order]
    seq = [curves[i] for i in order]
    knots = np.rint(np.vstack(seq) * np.array([1.0, 4.0])).astype(np.int8)
    return {"meta": meta, "index": np.r_[0, np.cumsum(list(map(len, seq)))], "curves": knots}


def main():
    start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    tracks = data("train")
    values = np.vstack(list(tracks.values()))
    x, y, mask = [torch.from_numpy(a).to(device) for a in samples(values)]
    confidence = torch.tensor(values[:, 6], device=device).clamp(0.15, 1.0)
    net = Envelope().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.009)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.002, total_steps=STEPS, pct_start=0.07)
    trace = []
    for step in range(STEPS):
        subset = torch.randint(len(x), (BATCH,), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = losses(net(x[subset]), y[subset], mask[subset])
        total = (loss * confidence[subset]).mean()
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0, error_if_nonfinite=True)
        optimizer.step()
        plan.step()
        if step == 0 or (step + 1) % 400 == 0:
            trace.append([step + 1, float(total.detach())])
            print(*trace[-1], round(time.monotonic() - start, 1), flush=True)
    net.eval()
    OUT.mkdir(exist_ok=True, parents=True)
    bank = motion(tracks)
    # Correlated variation of exposed partials in the calibration attacks.
    est, _ = predict(net, values[:, 1:6])
    ref = values[:, 7:47]
    residual = 20 * np.log10(np.maximum(ref, 0.001) / np.maximum(est, 0.001))
    residual[(est < 0.018) | (values[:, 6:7] < 0.7)] = 0
    bank["residual"] = np.linalg.cholesky(
        np.cov(residual.clip(-7, 7).T) + 0.03 * np.eye(40)
    ).astype(np.float32)
    np.savez_compressed(OUT / "motions.npz", **bank)
    torch.save(net.cpu().state_dict(), OUT / "envelope.pt")
    result = {
        "parameters": sum(p.numel() for p in net.parameters()),
        "frames": len(values),
        "notes": sum(len(np.unique(v[:, 0])) for v in tracks.values()),
        "motions": len(bank["meta"]),
        "steps": STEPS,
        "batch": BATCH,
        "seed": SEED,
        "device": device,
        "tracks": {i: sha(ROOT / "frames" / f"{i:02d}.npz") for i in tracks},
        "seconds": time.monotonic() - start,
        "loss": trace,
        "model": sha(OUT / "envelope.pt"),
        "curves": sha(OUT / "motions.npz"),
    }
    dump(OUT / "training.json", result)
    print(result)


if __name__ == "__main__":
    main()
