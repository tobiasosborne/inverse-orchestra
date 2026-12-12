"""Exploratory multi-speed observations after the first written test. No label input."""

import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .duet_data import AUDIO, ROOT, rows, sha

MULTI = ROOT / "speeds"
SPEEDS = (0.72, 0.84, 0.93, 1.0, 1.09, 1.20, 1.36)


@torch.inference_mode()
def observations(model, x, rate):
    frame = np.arange(round(len(x) * 50 / rate))
    out = []
    for ratio in SPEEDS:
        # Change both pitch and rate, then map evidence back to the original clock.
        speed = round(rate * ratio)
        curve = np.stack([z.detach().float().cpu().numpy() for z in model(x, speed)])
        out.append(np.array([np.interp(frame * rate / speed, np.arange(len(y)), y) for y in curve]))
    return np.array(out, dtype=np.float32)


def main():
    from beat_this.inference import Audio2Frames

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    start = time.monotonic()
    model = Audio2Frames(str(Path("weights/final0.ckpt")), device=device, float16=device == "cuda")
    MULTI.mkdir(exist_ok=True, parents=True)
    records = rows("train") + rows("dev") + rows("test")
    for i, r in enumerate(sorted(records, key=lambda r: r["room"] != "dry")):
        key = r["sha256"]
        path = AUDIO / (key + ".wav")
        if sha(path) != key:
            raise ValueError("Invalid input")
        file = MULTI / (key + ".npz")
        if not file.exists():
            x, rate = sf.read(path, dtype="float32")
            curves = observations(model, x, rate)
            np.savez_compressed(file, sha256=key, curves=curves, speeds=SPEEDS)
        print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
