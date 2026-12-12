"""Generate and seal paired note decisions on real oboe recordings before grading."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, lfilter

from experiments.adaptation import digest, dump
from experiments.layers import RATE, Room, propose
from experiments.oboe import Profile

from .oboe import JAN, ROOT, SONGS

OUT = Path("outputs/layers/round-1")
SEED = 3311


def impulse(seed):
    """Fixed simulated channel with reflections, high-frequency loss and a diffuse tail."""
    rng = np.random.default_rng(seed)
    t = np.arange(round(0.31 * RATE)) / RATE
    h = (t > 0.02) * rng.normal(size=len(t)) * np.exp(-t / 0.068)
    h *= 0.68 / np.linalg.norm(h)
    h[0] = 1
    h[rng.integers(100, 820, 4)] += [0.51, -0.39, 0.28, 0.22]
    return lfilter([0.50], [1, -0.50], h)


def capture(x, h, seed):
    """An imperfect linear response model must also tolerate compression, clicks and noise."""
    rng = np.random.default_rng(seed)
    wet = fftconvolve(x, h)[: len(x)]
    y = 0.32 * np.tanh(wet / 0.32)
    y += rng.normal(0, np.std(y) * 10 ** (-28 / 20), len(y))
    y[rng.integers(0, len(y), round(2 * len(y) / RATE))] += rng.choice(
        [-0.12, 0.12], round(2 * len(y) / RATE)
    )
    return y


def calibrate(h):
    probe = np.random.default_rng(SEED).normal(0, 0.04, 2 * RATE)
    probe[RATE:] = 0
    return Room.estimate(probe, capture(probe, h, SEED + 2))


def predict(out=OUT):
    if out.exists():
        raise FileExistsError(f"Preserving {out}")
    paths = sorted(
        p for p in SONGS.glob("*/tracks_normalized/01_ob.wav") if p.parents[1].name != JAN
    )
    if len(paths) != 9:
        raise ValueError("Expected nine distinct evaluation works")
    model = ROOT / "player.npz"
    with np.load(model) as w:
        base = Profile("smooth", w["iowa"])
        player = Profile("smooth", w["correction"], base)
    channel = impulse(SEED)
    rooms = {"matched": calibrate(channel), "mismatched": calibrate(impulse(SEED + 1))}
    out.mkdir(parents=True)
    metadata = {
        "seed": SEED,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "code": {
            str(p): digest(p)
            for p in [
                Path("scripts/layers.py"),
                Path("experiments/layers.py"),
                Path("experiments/oboe.py"),
                Path("experiments/recording.py"),
            ]
        },
        "model": digest(model),
        "files": {},
    }
    for i, path in enumerate(paths):
        x, r = sf.read(path)
        if x.ndim != 1 or r != RATE:
            raise ValueError("Expected mono 44.1 kHz recording")
        predictions = propose(x, base, player, {"original": None})
        predictions.update(propose(capture(x, channel, SEED + 10 + i), base, player, rooms))
        f = out / f"{i}.json"
        dump(f, {"song": path.parents[1].name, "audio": digest(path), "predictions": predictions})
        metadata["files"][f.name] = digest(f)
        print(i, f.name, digest(f), flush=True)
    dump(out / "seal.json", metadata)
    print("Seal", digest(out / "seal.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    predict(parser.parse_args().out)
