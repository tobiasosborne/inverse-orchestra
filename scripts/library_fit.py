"""Build the playback bank and save all first-pass predictions before grading."""

import argparse
import hashlib
import platform
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
import soundfile
import soxr

from experiments.library.features import VERSION
from experiments.library.learn import compile_bank, held_predictions, responses
from experiments.library.material import (
    MANIFEST,
    ROOT,
    digest,
    iowa_path,
    measure_iowa,
    sources,
    write,
)
from experiments.library.profile import ARMS


def fit_voice(job):
    row, folder = job
    pluck = row["role"] == "pizzicato"
    name = row["name"] + ("/pizzicato" if pluck else "")
    stem = name.lower().replace(" ", "_").replace("/", "_")
    archive = iowa_path(row)
    notes, audit = measure_iowa(archive, pluck)
    write(folder / (stem + ".json"), audit)
    np.savez_compressed(folder / (stem + ".npz"), **vars(notes))
    spectra, air, controls = responses(notes, pluck)
    if not pluck:
        result = held_predictions(notes)
        result["transfer"] = np.stack([spectra[arm] for arm in ARMS])
        np.savez_compressed(folder / (stem + "_predictions.npz"), **result)
    provenance = {
        **row,
        "range": [int(notes.pitch.min()), int(notes.pitch.max())],
        "counts": np.bincount(notes.dynamic + 1, minlength=3).tolist(),
        "pitches": [np.unique(notes.pitch[notes.dynamic == d]).tolist() for d in (-1, 0, 1)],
        "omitted": len(audit) - len(notes.pitch),
    }
    print(name, provenance["counts"], provenance["range"], flush=True)
    return name, provenance, spectra["combined"], air, controls


def sources_digest():
    paths = [
        MANIFEST,
        Path("benchmarks/library.md"),
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/library_grade.py"),
        *sorted(Path("experiments/library").glob("*.py")),
    ]
    return {str(p): digest(p) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 11))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output
    bank = root / "bank.npz"
    folder = root / "prediction"
    if bank.exists() or folder.exists() or (root / "freeze.json").exists():
        parser.error("Keep the first run intact. Supply a fresh --output directory.")
    start = time.perf_counter()
    code = sources_digest()
    folder.mkdir(parents=True)
    items = sources("train") + sources("pizzicato")
    with ProcessPoolExecutor(args.workers) as pool:
        voices = list(pool.map(fit_voice, ((row, folder) for row in items)))
    compile_bank(bank, voices)
    paths = [bank, *sorted(folder.iterdir())]
    files = {str(p.relative_to(root)): digest(p) for p in paths}
    signature = hashlib.sha256("".join(files.values()).encode()).hexdigest()
    if code != sources_digest():
        raise ValueError("Source changed during fitting")
    receipt = {
        "version": VERSION,
        "variants": ARMS,
        "workers": args.workers,
        "code": code,
        "files": files,
        "sha256": signature,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "soundfile": soundfile.__version__,
        "soxr": soxr.__version__,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "fit_seconds": time.perf_counter() - start,
        "largest_child_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    write(root / "freeze.json", receipt)
    print("bank", files["bank.npz"])
    print("prediction", signature, round(receipt["fit_seconds"], 1), "s")


if __name__ == "__main__":
    main()
