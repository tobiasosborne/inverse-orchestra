"""Re-estimate spectral ridges on the actual remaining error until progress stalls."""

import json

import numpy as np
import soundfile as sf
import torch

from .analysis import OUT
from .detail import refine


def improve(i, rounds=2):
    import time

    start = time.monotonic()
    folder = OUT / i
    d = dict(np.load(folder / "performance.npz"))
    x, sr = sf.read(f"data/mahler/{i}.mp3", dtype="float32", always_2d=True)
    y, rate = sf.read(folder / "final.wav", dtype="float32", always_2d=True)
    assert sr == rate and x.shape == y.shape
    norm = np.sum(x * x, dtype=np.float64)

    def loss(a):
        return float(np.sum((x - a) ** 2, dtype=np.float64) / norm)

    out = []
    prev = loss(y)
    for it in range(rounds):
        dest = folder / f"pass{it + 2}"
        before = prev
        candidate, notes, stats = refine(x, y, d, dest, steps=14, relax=max(0.34, 0.72 ** (it + 1)))
        after = loss(candidate)
        accepted = after < before
        out.append(
            {
                "path": dest.name,
                "before": before,
                "after": after,
                "tones": len(notes),
                "accepted": accepted,
            }
        )
        (dest / "detail.json").write_text(
            json.dumps({"records": stats, "tones": len(notes), "nmse": after}, indent=1)
        )
        print(
            i,
            it + 2,
            len(notes),
            round(before, 6),
            round(after, 6),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if not accepted:
            break
        y = candidate
        prev = after
        if after < 1.0e-10 or after > before * 0.99:
            break
    sf.write(folder / "pursuit.wav", y, sr, subtype="FLOAT")
    (folder / "pursuit.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    import sys

    torch.set_num_threads(3)
    for i in sys.argv[1:] or "41235":
        improve(i)
