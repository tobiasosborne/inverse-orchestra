"""Measure existing monophonic and instrument votes on private non-concert exercises."""

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soxr
import torch

from experiments.aria.parts import panels
from experiments.aria.register import estimate
from experiments.aria.solo import infer
from experiments.lied.infer import DEFAULT, DIGEST, Singer
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.singing import FPS, FRAMES, RATE

from .choir_read_data import BASE, DATASETS
from .choir_read_fit import configure, sources

LOCAL = BASE / "views"
STEPS = (0, -2, 2)


def registered(views):
    return np.sqrt(views[:, 0].max(axis=0) * views[:, 0].mean(axis=0))


def parts(net, wave, speed):
    from dettato.grouper.instruments import INSTRUMENTS

    from orchestra.listen import Listener

    ratio = 2 ** (speed / 12)
    audio = soxr.resample(wave, RATE * ratio, RATE) if speed else wave
    raw = Listener.pitched(net, np.pad(audio, (RATE, RATE)), (1.0,))
    if not raw:
        return {"instruments": INSTRUMENTS, "meta": np.zeros((0, 3))}
    data = raw["meta"].copy()
    data[:, :2] = (data[:, :2] - 1) * ratio
    data[:, 2] -= speed
    keep = (data[:, 1] > 0) & (data[:, 0] < FRAMES / FPS)
    return {
        "meta": data[keep],
        "prob": raw["prob"][keep],
        "repair": raw["repair"][keep],
        "instruments": INSTRUMENTS,
    }


def inputs():
    catalogue = Path("scripts/models.sha256")
    folder = Path("weights").resolve()
    if Path(os.environ.get("DETTATO_WEIGHTS", "")).resolve() != folder:
        raise ValueError("Set DETTATO_WEIGHTS to the prepared local weights directory")
    files = []
    for line in catalogue.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if file_sha256(name) != digest:
            raise ValueError("Changed detector weights")
        files.append(Path(name))
    model = DEFAULT / "model.json"
    if file_sha256(model) != DIGEST:
        raise ValueError("Unverified register model")
    return [
        *files,
        catalogue,
        model,
        *(DEFAULT / f for f in json.loads(model.read_text())["models"]),
        *sources(),
        Path("orchestra/listen.py"),
        Path("scripts/choir_read_views.py"),
        *(Path("experiments/lied") / (k + ".py") for k in ("audio", "read", "infer", "decode")),
        *sorted(Path("experiments/aria").glob("*.py")),
    ]


def compute(split, folder, data, seal, device, speeds):
    paths = inputs()
    verified = verify_run(Path.cwd(), data, seal)
    audio = data / "waves.npy"
    if str(audio) not in verified:
        raise ValueError("No matching audio")
    configure(device)
    from dettato import Dettato

    model = SimpleNamespace(device=device, net=Dettato.from_pretrained(device))
    singing = Singer(device=device)
    x = np.load(audio, mmap_mode="r", allow_pickle=False)
    score = folder / "views.npz"
    stamp = begin_run(
        Path.cwd(),
        folder,
        inputs=[*paths, audio, data / "seal.json"],
        outputs=[score],
        settings={"split": split, "device": device, "speeds": speeds, "seal": seal},
    )
    start = time.monotonic()
    curves = []
    for j, wav in enumerate(x):
        w = wav.copy()
        p = panels([parts(model, w, v) for v in speeds], FRAMES)
        shifted = np.stack([m for _, m in estimate(singing, w, RATE)])
        _, solo, _ = next(infer(shifted, p, np.zeros_like(p[0]), FRAMES / FPS, methods=("solo",)))
        curves.append((p, registered(shifted), solo))
        if (j + 1) % 12 == 0 or j == 0:
            print(
                split,
                j + 1,
                round(time.monotonic() - start, 1),
                round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else 0,
                flush=True,
            )
    evidence, register, solo = map(np.stack, zip(*curves, strict=True))
    with score.open("xb") as file:
        np.savez_compressed(file, parts=evidence, register=register, solo=solo)
    h = stamp.seal()
    verify_run(Path.cwd(), folder, h)
    print(split, h, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("seal")
    p.add_argument("--data", type=Path, default=DATASETS)
    p.add_argument("--out", type=Path, default=LOCAL)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--single", action="store_true")
    args = p.parse_args()
    compute(
        args.split,
        args.out / args.split,
        args.data / args.split,
        args.seal,
        args.device,
        (0,) if args.single else STEPS,
    )
