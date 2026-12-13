"""An independent mix draw with original instrumental exercises and room variation."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, firwin2

from experiments.provenance import begin_run, verify_run
from experiments.singing import FRAMES, RATE, SAMPLES

from .choir_read_data import BASE, BEDS, DATASETS, bed, cut, hall, level, produce, schedule
from .duet_data import dump

PAIR = Path("runs/portfolio/paired")
OUT = BASE / "augmented"
SIZE = 1792
SEED = 4096


def normalize(x):
    return x / max(1e-6, level(x))


def new_mix(job):
    j, r = job
    rng = np.random.default_rng(SEED + j)
    row = dict(
        r,
        seed=int(rng.integers(2**30)),
        fraction=float(rng.random()),
        bed_fraction=float(rng.random()),
        speed=float(2 ** (rng.uniform(-4, 4) / 12)),
        crowd=bool(rng.random() < 0.73),
        db=None,
    )
    if rng.random() < 0.095:
        row.update(kind="orchestra", stems=[None] * 4)
    described, voice, y = produce(("train", row))
    inst, _ = cut(
        bed(str(rng.choice(BEDS["train"]))), 2 ** (rng.uniform(-4.0, 4.0) / 12), rng.random()
    )
    inst = normalize(inst)
    if rng.random() < 0.75:
        with np.load(PAIR / f"{int(rng.integers(96)):04}.npz", allow_pickle=False) as data:
            arr = data[str(rng.choice(("recorded", "synthetic")))]
            i = int(rng.integers(len(arr) - SAMPLES))
            extra = normalize(arr[i : i + SAMPLES])
            inst = extra if rng.random() < 0.4 else inst + extra * rng.uniform(0.55, 1.8)
    if rng.random() < 0.75:
        inst = hall(inst, rng)
    db = rng.uniform(-11, 7)
    track = 10 ** (db / 20) * normalize(voice)
    if described["kind"] == "orchestra" or rng.random() < 0.90:
        track = track + normalize(inst)
    if rng.random() < 0.72:
        track = hall(track, rng)
    # A smooth recording-chain tilt affects the entire mixture.
    frequency = [0, 125, 350, 820, 1700, 3600, 5900, RATE // 2]
    response = 10 ** (rng.uniform(-6, 6, len(frequency)) / 20)
    filt = firwin2(181, frequency, response, fs=RATE)
    track = fftconvolve(track, filt, mode="same")
    track += rng.standard_normal(len(track)) * rng.uniform(0.001, 0.015)
    if rng.random() < 0.45:
        track = np.tanh(track * rng.uniform(0.05, 0.35))
    return (track / max(1e-6, np.abs(track).max())).astype(np.float32), y


def run(args):
    train = args.data / "train"
    original = args.data / "dev"
    verify_run(Path.cwd(), train, args.train)
    verified = verify_run(Path.cwd(), original, args.dev)
    dev = args.out / "dev"
    inputs = [original / "seal.json", *map(Path, verified), Path("scripts/choir_read_expand.py")]
    paths = [dev / Path(k).name for k in verified]
    freeze = begin_run(
        Path.cwd(), dev, inputs=inputs, outputs=paths, settings={"original": args.dev}
    )
    for src, dst in zip(verified, paths, strict=True):
        shutil.copyfile(src, dst)
    h = freeze.seal()
    verify_run(Path.cwd(), dev, h)
    print("dev", h, flush=True)
    spec = json.loads((train / "freeze.json").read_text())
    folder = args.out / "train"
    source = [
        *map(Path, spec["inputs"]),
        train / "seal.json",
        Path("scripts/choir_read_expand.py"),
        *(PAIR / f"{k:04}.npz" for k in range(96)),
    ]
    files = [folder / p for p in ("waves.npy", "labels.npy", "cases.json")]
    freeze = begin_run(
        Path.cwd(),
        folder,
        inputs=source,
        outputs=files,
        settings={"train": args.train, "size": SIZE, "seed": SEED, "split": "train"},
    )
    rows = schedule("train")[:SIZE]
    x = np.lib.format.open_memmap(files[0], mode="w+", dtype=np.float32, shape=(SIZE, SAMPLES))
    y = np.zeros((SIZE, 4, FRAMES), np.float32)
    with ProcessPoolExecutor(args.workers) as executor:
        for i, (signal, pitch) in enumerate(executor.map(new_mix, enumerate(rows), chunksize=2)):
            x[i] = signal
            y[i] = pitch
            if (i + 1) % 256 == 0:
                print("mixed", i + 1, flush=True)
    del x
    np.save(files[1], y, allow_pickle=False)
    dump(files[2], {"base_rows": list(range(SIZE)), "mix_seed_offset": SEED})
    h = freeze.seal()
    verify_run(Path.cwd(), folder, h)
    print("train", h, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train")
    p.add_argument("dev")
    p.add_argument("--data", type=Path, default=DATASETS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 6))
    run(p.parse_args())
