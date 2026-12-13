"""Transcribe independent audio files. Use hashes as the only forecast identifiers."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.lied.infer import DEFAULT, DIGEST
from experiments.lied.study import Study, locked_fits
from experiments.provenance import begin_run, file_sha256, verify_run

LOCK = Path("benchmarks/lied-decision.json")
FITS = Path("runs/lied/fits")


def sources():
    return [
        Path(__file__),
        *[
            Path("experiments/lied") / (k + ".py")
            for k in ("__init__", "audio", "control", "decode", "infer", "network", "read", "study")
        ],
        *Path("experiments/singing").glob("*.py"),
    ]


def infer(
    audio, dest, device, bank=DEFAULT, digest=DIGEST, *, controls=False, lock=LOCK, fits=FITS
):
    torch.set_num_threads(3)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if controls and json.loads(lock.read_text())["model"] != digest:
        raise ValueError("Controls and model digest disagree")
    study = Study(bank, digest, device, fits=locked_fits(fits, lock) if controls else None)
    files = {file_sha256(p): p for p in audio}
    if not files or len(files) != len(audio):
        raise ValueError("Supply distinct recordings")
    outputs = {k: dest / "estimates" / f"{k}.npz" for k in sorted(files)}
    freeze = begin_run(
        Path.cwd(),
        dest,
        inputs=[*sources(), *study.paths, *files.values(), *([lock] if controls else [])],
        outputs=list(outputs.values()),
        settings={
            "model": digest,
            "device": device,
            "controls": controls,
            "torch": torch.__version__,
        },
    )
    start = time.monotonic()
    (dest / "estimates").mkdir()
    for key, path in outputs.items():
        wave, sr = sf.read(files[key], dtype="float32", always_2d=True)
        methods = study.estimate(wave, sr)
        predictions = {"samples": len(wave), "sample_rate": sr}
        for name, (pitch, presence, notes) in methods.items():
            predictions.update(
                {name + "_pitch": pitch, name + "_presence": presence, name + "_notes": notes}
            )
        with path.open("xb") as f:
            np.savez_compressed(f, **predictions)
        print(
            key, len(methods["adapted"][2]), "notes", round(time.monotonic() - start, 1), flush=True
        )
    seal = freeze.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Predictions", seal, flush=True)
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=DEFAULT)
    parser.add_argument("--digest", default=DIGEST)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--fits", type=Path, default=FITS)
    a = parser.parse_args()
    infer(a.audio, a.out, a.device, a.bank, a.digest, controls=a.controls, lock=a.lock, fits=a.fits)


if __name__ == "__main__":
    main()
