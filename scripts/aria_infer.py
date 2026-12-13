"""Combine frozen listening perspectives into a dominant-singer proposal."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.aria.parts import panels
from experiments.aria.register import STEPS
from experiments.aria.solo import METHODS, infer
from experiments.aria.vibrato import motion
from experiments.lied.audio import prepare
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.views import VIEWS, Views


def analyze(item):
    key, recording, register, out, cache_dir, methods = item
    cache = Views(directory=cache_dir)
    wave, sr = sf.read(recording, dtype="float32", always_2d=True)
    mono, count = prepare(wave, sr)
    seconds = len(wave) / sr
    del wave
    with np.load(register, allow_pickle=False) as data:
        if set(data.files) != set(map(str, STEPS)):
            raise ValueError("Incomplete register bundle")
        versions = np.stack([data[str(i)] for i in STEPS]).astype(np.float32)
    start = time.monotonic()
    evidence = panels([cache.load(view, key) for view in VIEWS], count)
    vibrato = motion(mono, count) if "motion" in methods else np.zeros_like(evidence[0])
    data = {}
    for name, y, events in infer(versions, evidence, vibrato, seconds, methods=methods):
        data[name + "_pitch"] = y
        data[name + "_notes"] = events
    with out.open("xb") as f:
        np.savez_compressed(f, **data)
    return key, len(data["solo_notes"]), round(time.monotonic() - start, 1)


def run(
    recordings,
    register,
    digest,
    out,
    *,
    workers=2,
    cache_dir=Path("runs/sections/acoustic"),
    controls=True,
):
    inputs = verify_run(Path.cwd(), register, digest)
    cache = Views(directory=cache_dir)
    jobs = []
    methods = METHODS if controls else ("solo",)
    required = [
        Path(__file__),
        register / "seal.json",
        "experiments/lied/audio.py",
        "experiments/lied/decode.py",
        "experiments/lied/network.py",
        "experiments/singing/__init__.py",
        "experiments/sections/views.py",
        "experiments/provenance/cache.py",
        *Path("experiments/aria").glob("*.py"),
    ]
    seen = set()
    for path in recordings:
        key = file_sha256(path)
        reading = register / (key + ".npz")
        if key in seen or str(reading) not in inputs:
            raise ValueError("Missing or repeated signed register prediction")
        seen.add(key)
        required.extend([path, reading, *(cache.path(v, key) for v in VIEWS)])
        jobs.append((key, path, reading, out / "estimates" / (key + ".npz"), cache_dir, methods))
    stamp = begin_run(
        Path.cwd(),
        out,
        inputs=required,
        outputs=[row[3] for row in jobs],
        settings={"register": digest, "methods": list(methods), "dominant_voice_only": True},
    )
    (out / "estimates").mkdir()
    with ProcessPoolExecutor(workers) as pool:
        for key, count, elapsed in pool.map(analyze, sorted(jobs)):
            print(key[:9], count, elapsed, flush=True)
    seal = stamp.seal()
    verify_run(Path.cwd(), out, seal)
    print("Solo line seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path, nargs="+")
    p.add_argument("--register", type=Path, required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("runs/sections/acoustic"))
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument("--solo", action="store_true")
    args = p.parse_args()
    run(
        args.audio,
        args.register,
        args.digest,
        args.out,
        workers=args.workers,
        cache_dir=args.cache,
        controls=not args.solo,
    )
