"""Bundle the inference-only files and retain the independent fit seals."""

import argparse
import json
import shutil
from pathlib import Path

from experiments.polyphony.acoustic import BANK
from experiments.polyphony.detect import FIT, FORMAT
from experiments.provenance import begin_run, file_sha256, verify_run
from scripts.polyphony_graph import GRAPH
from scripts.polyphony_priors import PRIORS
from scripts.polyphony_timing import TIMING


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_seal")
    parser.add_argument("graph_seal")
    parser.add_argument("timing_seal")
    args = parser.parse_args()
    seals = {PRIORS: args.prior_seal, GRAPH: args.graph_seal, TIMING: args.timing_seal}
    for path, sha in seals.items():
        verify_run(Path.cwd(), path, sha)
    files = {
        "prior.npz": PRIORS / "full.npz",
        "bank.npz": BANK,
        "detector.npz": GRAPH / "detector.npz",
        "acoustic.npz": GRAPH / "acoustic.npz",
        "timing.joblib": TIMING / "model.joblib",
    }
    settings = {path.name: sha for path, sha in seals.items()}
    inputs = [
        *files.values(),
        *(path / "seal.json" for path in seals),
        Path(__file__),
        *Path("experiments/polyphony").glob("*.py"),
    ]
    receipt = FIT / "model.json"
    frozen = begin_run(
        Path.cwd(),
        FIT,
        inputs=inputs,
        outputs=[receipt, *(FIT / name for name in files)],
        settings=settings,
    )
    for name, file in files.items():
        shutil.copyfile(file, FIT / name)
    info = {
        "format": FORMAT,
        "files": {name: file_sha256(FIT / name) for name in files},
        "seals": settings,
    }
    receipt.write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
    print("seal", frozen.seal())
    print("receipt", file_sha256(receipt))


if __name__ == "__main__":
    main()
