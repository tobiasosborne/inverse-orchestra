"""Measure the training and development waveforms independently of all labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.provenance import file_manifest, file_sha256, manifest_digest
from experiments.resonance import Calibration, Evidence, calibrate, describe
from experiments.resonance.observe import BANK
from orchestra.corpus import material

ROOT = Path("runs/resonance")
MIXES = Path("data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz")
WEIGHTS = Path("weights/sections.npz")
MODES = ("shared", "self", "other")


def waveform(path):
    return MIXES / (path.stem + ".wav")


def cases(split):
    train = material("train")
    return [(path, train[(i + 19) % len(train)]) for i, path in enumerate(material(split))]


def measure(path, donor):
    """Match the waveform to the original cache, then pass only timing and pitch."""
    with np.load(path) as d:
        if str(d["sha256"]) != file_sha256(waveform(path)):
            raise ValueError(f"Unmatched audio for {path.name}")
        notes = d["meta"][:, :3]
    calibrations = {
        "shared": Calibration(),
        "self": calibrate(waveform(path)),
        "other": calibrate(waveform(donor)),
    }
    return {k: describe(waveform(path), notes, calibration=c) for k, c in calibrations.items()}


def key(path, donor):
    inputs = [
        path,
        waveform(path),
        waveform(donor),
        BANK,
        Path(__file__),
        "experiments/resonance/observe.py",
        "experiments/library/play.py",
        "experiments/library/features.py",
        "orchestra/parts.py",
    ]
    return manifest_digest(file_manifest(Path.cwd(), inputs))


def save(item):
    path, donor = item
    result = measure(path, donor)
    arrays = {"key": key(path, donor), "notes": result["self"].notes}
    for mode, e in result.items():
        arrays[mode + "_calibration"] = json.dumps(asdict(e.calibration))
        arrays[mode + "_body"] = e.body
        arrays[mode + "_section"] = e.section
    out = ROOT / "features" / path.name
    np.savez_compressed(out, **arrays)
    return path.name, len(arrays["notes"])


def load(item):
    path, donor = item
    with np.load(ROOT / "features" / path.name) as a:
        if str(a["key"]) != key(path, donor):
            raise ValueError(f"Stale features for {path.name}")
        return {
            mode: Evidence(
                a["notes"],
                a[mode + "_body"],
                a[mode + "_section"],
                Calibration(**json.loads(str(a[mode + "_calibration"]))),
            )
            for mode in MODES
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=6)
    args = parser.parse_args()
    (ROOT / "features").mkdir(exist_ok=True, parents=True)
    jobs = cases("train") + cases("dev")
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (name, n) in enumerate(pool.map(save, jobs), 1):
            print(i, name, n, flush=True)


if __name__ == "__main__":
    main()
