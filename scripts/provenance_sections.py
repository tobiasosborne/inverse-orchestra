"""Refit the existing section classifier from BSED 01–10 and record the comparison."""

import argparse
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy
import torch

from experiments.provenance import (
    _atomic_file,
    _write_record,
    begin_run,
    file_manifest,
    file_sha256,
    verify_run,
)
from experiments.provenance.sections import RECIPE, load_verified_sections, section_array_hashes
from orchestra.corpus import ANNOTATIONS, material, reference
from orchestra.train import features, fit, targets

SOURCE = [
    "orchestra/__init__.py",
    "orchestra/corpus.py",
    "orchestra/evidence.py",
    "orchestra/parts.py",
    "orchestra/train.py",
    "scripts/provenance_sections.py",
    "experiments/provenance/__init__.py",
    "experiments/provenance/sections.py",
]
DEPLOYED = Path("weights/sections.npz")
DEFAULT_DIR = Path("runs/provenance/sections-bsed-01-10")


def refit(run_dir: Path) -> bool:
    root = Path.cwd()
    evidence = material("train")
    annotations = [ANNOTATIONS / f"{path.stem}.csv" for path in evidence]
    refit_path = run_dir / "refit.npz"
    record_path = run_dir / "training.json"
    settings = {
        "recipe": RECIPE,
        "device": "cpu",
        "torch_threads": 2,
        "torch_deterministic_algorithms": True,
        "seed_range_inclusive": [661, 666],
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    run = begin_run(
        root,
        run_dir,
        inputs=[*evidence, *annotations, *SOURCE, DEPLOYED],
        outputs=[refit_path, record_path],
        settings=settings,
    )
    torch.set_default_device("cpu")
    rows = []
    for path in evidence:
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        notes, _ = reference(path)
        rows.append((features(data)[0], targets(data["meta"], notes)))
    weights = fit(rows)
    with _atomic_file(refit_path) as output:
        np.savez_compressed(output, **weights)
    fit_hashes = section_array_hashes(weights)
    with np.load(DEPLOYED, allow_pickle=False) as archive:
        deployed_hashes = section_array_hashes(dict(archive))
    verified = fit_hashes == deployed_hashes
    record_digest = _write_record(
        record_path,
        {
            "format": 1,
            **settings,
            "status": "verified" if verified else "different",
            "source": file_manifest(root, SOURCE),
            "evidence": file_manifest(root, evidence),
            "annotations": file_manifest(root, annotations),
            "refit": {
                "path": refit_path.resolve().relative_to(root).as_posix(),
                "sha256": file_sha256(refit_path),
                "arrays": fit_hashes,
            },
            "deployed": {
                "path": DEPLOYED.as_posix(),
                "sha256": file_sha256(DEPLOYED),
                "arrays": deployed_hashes,
            },
            "freeze_sha256": run.freeze_digest,
        },
    )
    seal_digest = run.seal()
    verify_run(root, run_dir, seal_digest)
    if verified:
        load_verified_sections(root, record_path, record_digest)
    print("Section fit", "verified" if verified else "differs from deployment")
    print("Training record SHA-256", record_digest)
    print("Run seal SHA-256", seal_digest)
    return verified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    if not refit(args.run_dir):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
