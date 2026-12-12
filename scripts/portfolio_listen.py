"""Measure the two matched exercises with the identical frozen neural listener."""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run

from .duet_metrics import pair

PASSES = ("recorded", "synthetic")
DEST = Path("runs/portfolio/evidence")


def paired(d, truth):
    """Match repaired outputs to unique source attacks in the mixed audio."""
    accepted = np.flatnonzero(d["repair"] > 0)
    notes = d["meta"][accepted, :3].astype(float)
    ref, idx = pair(truth, notes, tol=0.08, player=False).T
    # A true unison has no unique timbre label, even if it matches once.
    coincident = (truth[:, None, 2] == notes[idx, 2]) & (
        abs(truth[:, None, 0] - notes[idx, 0]) <= 0.08
    )
    single = coincident.sum(axis=0) == 1
    return ref[single], accepted[idx[single]]


def run(root, seal, dest, device):
    from orchestra.listen import Listener, retune

    manifest = verify_run(Path.cwd(), root, seal)
    clips = [Path(f) for f in sorted(manifest)]
    model_list = Path("scripts/models.sha256")
    subprocess.run(["sha256sum", "-c", "--quiet", str(model_list)], check=True)
    inputs = [
        *clips,
        root / "freeze.json",
        root / "seal.json",
        Path(__file__),
        "scripts/duet_metrics.py",
        "orchestra/listen.py",
        model_list,
        *(s.split(maxsplit=1)[1] for s in model_list.read_text().splitlines() if s),
    ]
    outputs = [dest / p.name for p in clips]
    receipt = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=outputs,
        settings={
            "exercises": seal,
            "device": device,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    start = time.monotonic()
    net = Listener(device)
    total = np.zeros(4, int)
    for i, (p, out) in enumerate(zip(clips, outputs, strict=True), 1):
        with np.load(p, allow_pickle=False) as data:
            # The listener gets an unfamiliar waveform without gold timings.
            detected = {}
            for arm in PASSES:
                wave = data[arm]
                detected[arm] = net.pitched(wave, retune.ratio(wave))
            truth = data["notes"]
        examples = {}
        indices = []
        for arm, d in detected.items():
            ref, ix = paired(d, truth)
            examples[arm + "_ref"] = ref
            examples[arm + "_target"] = truth[ref, 3].astype(int)
            for name in ("meta", "prob", "hidden", "emb"):
                examples[arm + "_" + name] = d[name][ix]
            indices.append(ref)
        exact = np.intersect1d(*indices)
        total += np.array([len(truth), *map(len, indices), len(exact)])
        with out.open("xb") as f:
            np.savez_compressed(f, **examples)
        print(
            i,
            "offered, measured, synthesized, both",
            total.tolist(),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    if verify_run(Path.cwd(), root, seal) != manifest:
        raise ValueError("Training material changed")
    result = receipt.seal()
    verify_run(Path.cwd(), dest, result)
    print("Listener receipt", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exercises", type=Path)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    run(args.exercises, args.seal, args.out, args.device)
