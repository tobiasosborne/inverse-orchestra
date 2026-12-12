"""Train a mixture-consistent separator only on the eight designated calibration excerpts."""

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from experiments.duet.separate import CROP, SR, Splitter, training_loss

from .duet_data import DEV, ROOMS, ROOT, dump, sha, split

SEED = 2197


def source(audio):
    x, rate = sf.read(audio, dtype="float32", always_2d=True)
    return soxr.resample(x.mean(1), rate, SR)


def bank(device):
    segments = []
    sizes = []
    hashes = {}
    for i in range(1, 21):
        if split(i) != "train":
            continue
        for room in ROOMS:
            paths = [DEV / f"{i:02d}_{k}_{room}.wav" for k in ("PF", "VN")]
            for f in paths:
                hashes[f.name] = sha(f)
            pair = np.stack([source(f) for f in paths])
            pair = pair / np.maximum(np.std(pair, axis=1, keepdims=True), 1e-6)
            segments.append(pair)
            sizes.append(pair.shape[1])
    return torch.tensor(np.concatenate(segments, axis=1), device=device), np.array(sizes), hashes


def remix(samples, lengths, n, rng):
    # Half of the items retain real synchrony. Half recombine independent
    # phrases, players and rooms so the model cannot just memorize the duet.
    source_idx = rng.integers(len(lengths), size=(2, n))
    start = rng.uniform(size=(2, n))
    speed = 2 ** rng.uniform(-0.135, 0.135, size=(2, n))
    for mat in (source_idx, start, speed):
        mat[1, : n // 2] = mat[0, : n // 2]
    base = np.r_[0, np.cumsum(lengths)[:-1]]
    start = (start * (lengths[source_idx] - CROP * 1.14)).astype(int)
    dev = samples.device
    speed = torch.as_tensor(speed, dtype=torch.float32, device=dev)
    offsets = torch.as_tensor(start + base[source_idx], device=dev)
    positions = speed[:, :, None] * torch.arange(CROP, device=dev)
    idx = positions.long()
    fraction = positions - idx
    idx += offsets[:, :, None]
    tracks = torch.arange(2, device=dev)[:, None, None]
    audio = torch.lerp(samples[tracks, idx], samples[tracks, idx + 1], fraction)
    gain = 10 ** rng.uniform(-0.35, 0.35, size=(2, n))
    gain[rng.integers(2), -1] *= 0.0
    return (audio * torch.tensor(gain, dtype=torch.float32, device=dev)[:, :, None]).transpose(0, 1)


def train(steps, batch, folder):
    start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    rng = np.random.default_rng(SEED)
    torch.backends.cudnn.allow_tf32 = True
    model = Splitter().to(device=device, memory_format=torch.channels_last)
    params = sum(p.numel() for p in model.parameters())
    print(device, params, "parameters", flush=True)
    samples, lengths, hashes = bank(device)
    print(samples.shape, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.002, total_steps=steps, pct_start=0.08
    )
    folder.mkdir(exist_ok=True, parents=True)
    output = folder / "splitter.pt"
    state = folder / "training.pt"
    first = 0
    if state.exists():
        saved = torch.load(state, map_location=device, weights_only=True)
        if saved["hashes"] != hashes or saved["steps"] != steps or saved["batch"] != batch:
            raise ValueError("Different training data or configuration")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        rng.bit_generator.state = saved["rng"]
        first = saved["step"]
    losses = []
    for i in range(first, steps):
        target = remix(samples, lengths, batch, rng)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = training_loss(model, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
        if (i + 1) % 100 == 0 or i + 1 == steps:
            value = float(torch.stack(losses).mean())
            losses.clear()
            print(
                i + 1,
                round(value, 5),
                round(time.monotonic() - start, 1),
                torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                flush=True,
            )
            data = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "rng": rng.bit_generator.state,
                "steps": steps,
                "batch": batch,
                "hashes": hashes,
                "step": i + 1,
            }
            tmp = state.with_suffix(".pending")
            torch.save(data, tmp)
            tmp.replace(state)
    torch.save(model.state_dict(), output)
    dump(
        folder / "fit.json",
        {
            "inputs": hashes,
            "params": params,
            "iterations": steps,
            "batch": batch,
            "seed": SEED,
            "sha256": sha(output),
            "device": device,
            "seconds": time.monotonic() - start,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--folder", type=Path, default=ROOT / "separator")
    args = parser.parse_args()
    train(args.steps, args.batch, args.folder)
