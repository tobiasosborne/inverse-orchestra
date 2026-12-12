"""Recompute acoustic descriptors on the same recordings at their original tuning."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.provenance import begin_run, verify_run
from experiments.resonance import Calibration, calibrate, describe
from experiments.resonance.readout import MODELS
from scripts.resonance_data import MIXES, ROOT, WEIGHTS, cases, waveform
from scripts.resonance_predict import score

RAW = MIXES.parent / "wav_44100"
MODES = ("shared", "self", "other", "tuning", "colour")


def raw_path(p):
    return RAW / (p.stem + ".wav")


def process(job):
    (path, donor), folder = job
    audio = raw_path(path)
    self = calibrate(audio)
    options = (
        Calibration(),
        self,
        calibrate(raw_path(donor)),
        Calibration(cents=self.cents),
        replace(self, cents=0),
    )
    with np.load(path) as a:
        d = dict(a)
    results = {
        name: describe(audio, d["meta"][:, :3], calibration=c)
        for name, c in zip(MODES, options, strict=True)
    }
    models = {k: dict(np.load(MODELS / (k + ".npz"))) for k in ("wave", "control", "fusion")}
    real, other, est = score(d, results, dict(np.load(WEIGHTS)), models)
    np.savez_compressed(folder / path.name, real=real, other=other, **est)
    return path.name, {
        "profile": asdict(self),
        "duration_difference_s": sf.info(audio).duration - sf.info(waveform(path)).duration,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("original_seal")
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=6)
    parser.add_argument("--run", type=Path, default=ROOT / "transfer")
    args = parser.parse_args()
    verify_run(Path.cwd(), args.original, args.original_seal)
    previous = json.loads((args.original / "freeze.json").read_text())
    if previous["settings"]["split"] != "test":
        raise ValueError("Expected historical split")
    jobs = cases("test")
    inputs = [
        *previous["inputs"],
        args.original / "seal.json",
        Path(__file__),
        "benchmarks/resonance-transfer.md",
        *(raw_path(p) for item in jobs for p in item),
    ]
    profiles = args.run / "profiles.json"
    freeze = begin_run(
        Path.cwd(),
        args.run,
        inputs=inputs,
        outputs=[profiles, *(args.run / p.name for p, d in jobs)],
        settings={"split": "test", "threshold": 0.36, "doubling": [0.44], "modes": MODES},
    )
    with ProcessPoolExecutor(args.workers) as pool:
        info = dict(pool.map(process, ((item, args.run) for item in jobs)))
    profiles.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print("seal", freeze.seal(), flush=True)


if __name__ == "__main__":
    main()
