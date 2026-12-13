"""Local provenance and audio I/O shared by the studio experiments."""

import json
import resource
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.performance import PerformanceConfig

BANK = Path("runs/library/bank.npz")
BANK_HASH = "0ca933de932a6b015d229fae4b06bf5dea806741aa330d1e5777aafbd9e14684"
ROOT = Path("runs/acoustics")
OUT = Path("outputs/acoustics")
CASES = ("A", "B", "phase", "independent")
SONGS = ("calls", "answers", "crossing-light")


def config():
    return PerformanceConfig(
        bank_path=str(BANK),
        sample_rate=24000,
        preset="chamber_orchestra",
        mode="readback",
        seed=2026,
        max_workers=1,
        block_seconds=6,
    )


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False, sort_keys=True, default=lambda x: x.item())
        f.write("\n")


def wav(path, x, sr):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite stereo audio")
    sf.write(path, x, sr, subtype="FLOAT")


def sources(*scripts):
    files = [
        Path("scripts/acoustics_common.py"),
        Path("symphony/score.py"),
        Path("orchestra/parts.py"),
        Path("experiments/provenance/__init__.py"),
        BANK,
        Path("experiments/library/features.py"),
        Path("experiments/library/play.py"),
    ]
    files.extend(Path("scripts") / ("acoustics_" + s + ".py") for s in scripts)
    files.extend(sorted(Path("symphony/performance").glob("*.py")))
    files.extend(sorted(Path("experiments/acoustics").glob("*.py")))
    return files


def freeze(dest, inputs, outputs, *, scripts, settings):
    if file_sha256(BANK) != BANK_HASH:
        raise ValueError("Changed instrument bank")
    return begin_run(
        Path.cwd(),
        dest,
        inputs=[*sources(*scripts), *inputs],
        outputs=[dest / "files" / k for k in outputs],
        output_dirs=[dest / "files"],
        settings={
            **settings,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )


def finish(dest, run):
    seal = run.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Seal", dest, seal, flush=True)
    return seal


def verified(dest, seal):
    return verify_run(Path.cwd(), dest, seal)


def stats():
    return {"max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
