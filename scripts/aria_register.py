"""Seal voice evidence under a fixed series of pitch and speed changes."""

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.aria.register import STEPS, estimate
from experiments.lied import Singer
from experiments.lied.infer import DEFAULT
from experiments.provenance import begin_run, file_sha256, verify_run


def run(audio, out, device, bank=DEFAULT):
    torch.set_num_threads(3)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.13)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    files = {file_sha256(p): p for p in audio}
    if not files or len(files) != len(audio):
        raise ValueError("Expected distinct input recordings")
    names = {h: out / (h + ".npz") for h in files}
    inputs = [
        *files.values(),
        bank / "model.json",
        *sorted(bank.glob("*.npz")),
        "experiments/aria/register.py",
        "experiments/aria/__init__.py",
        *Path("experiments/lied").glob("*.py"),
        *Path("experiments/singing").glob("*.py"),
        Path(__file__),
    ]
    study = begin_run(
        Path.cwd(),
        out,
        inputs=inputs,
        outputs=names.values(),
        settings={"semitones": list(STEPS), "device": device, "torch": str(torch.__version__)},
    )
    singer = Singer(bank, device=device)
    start = time.monotonic()
    for key in sorted(files):
        wave, sr = sf.read(files[key], dtype="float32", always_2d=True)
        variants = {}
        for shift, p in estimate(singer, wave, sr):
            if not np.isfinite(p).all():
                raise ValueError("Invalid posterior")
            variants[str(shift)] = p.astype(np.float16)
            print(key[:9], shift, round(time.monotonic() - start, 1), flush=True)
        with names[key].open("xb") as f:
            np.savez_compressed(f, **variants)
    digest = study.seal()
    verify_run(Path.cwd(), out, digest)
    print("Register seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    run(a.audio, a.out, a.device)
