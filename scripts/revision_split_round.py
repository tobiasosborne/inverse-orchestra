"""Freeze changes from held-out predictions of reset versus sustained harmonics."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.revision.calibration import Model
from experiments.revision.reattack import Boundary
from experiments.revision.splits import METHODS, apply_splits, matrix, probability, select
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump
from .revision_crossfit import DEST as PRIOR
from .revision_crossfit import checked_models
from .revision_data import CROSSFIT
from .revision_splits import DEST

CROSS_SEAL = "37b0c23a590cd2af0f27e6e0eab26d54ac3680256f23de4df02600755b47dc0c"
SPLIT_FIT = "fcb3e5ec9e4a16970b637ac70be73cb5d4449617f7a62a94922962d584f12422"
ROOT = Path("outputs/revision/reset")
MODELS = Path("runs/revision/reset")


def run_one(job):
    key, folder, features, dest, previous = job
    original = CROSSFIT / "predictions" / key
    score = Score.load(original / "unisons/ledger.json")
    clock = Clock.from_dict(
        json.loads((original / "attempt.json").read_text())["clocks"]["chamber"]["selected"]
    )
    doc = json.loads((features / (key + ".json")).read_text())
    candidates = tuple(Boundary(**n) for n in doc["proposals"])
    post = {k: probability(Model.load(folder / (k + ".npz")), matrix(doc, k)) for k in METHODS}
    actions = select(score, candidates, post, doc["measured"])
    records = {}
    seen = {(): {"path": "base"}}
    for arm, ids in actions.items():
        identity = tuple(sorted(ids))
        if identity not in seen:
            try:
                new = apply_splits(score, clock, candidates, post["joint"], ids)
                report = edition(new, dest / arm)
                seen[identity] = {
                    "path": arm,
                    "written": report["written"],
                    "attacks": len(new.attacks),
                }
            except Exception as exc:  # noqa: BLE001 - mark every failed score for the grader
                seen[identity] = {"path": arm, "failure": str(exc)}
        records[arm] = {**seen[identity], "add": ids, "drop": []}

    # Keep the calibrated primary list fixed. Only add an interior boundary
    # when its carrier still exists and no new coincident attack is present.
    state = json.loads((previous / "report.json").read_text())
    path = state["methods"]["joint"]["path"]
    base = score if path == "base" else Score.load(previous / path / "ledger.json")
    eligible = {n.source: n for n in base.attacks if n.source >= 0}
    more = []
    for i in actions["protected"]:
        where = candidates[i]
        n = eligible.get(where.source)
        if n is not None and not any(
            a.pitch == n.pitch and abs(a.start - where.time) < 0.085 for a in base.attacks
        ):
            more.append(i)
    try:
        combined = apply_splits(base, clock, candidates, post["joint"], more)
        report = edition(combined, dest / "combined")
        records["combined"] = {
            "path": "combined",
            "add": more,
            "drop": [],
            "written": report["written"],
        }
    except Exception as exc:  # noqa: BLE001 - retain failed combined drafts
        records["combined"] = {"path": "combined", "failure": str(exc), "add": more, "drop": []}
    dump(
        dest / "report.json",
        {"key": key, "methods": records, "scores": {k: v.tolist() for k, v in post.items()}},
    )
    print(
        key[:9],
        len(actions["protected"]),
        len(actions["joint"]),
        len(actions["top_joint"]),
        flush=True,
    )


def run(src, models, seal, cross, cross_seal, dest, workers):
    assigned, files = checked_models(models, seal)
    spec = json.loads((models / "freeze.json").read_text())
    raw = verify_run(Path.cwd(), src, spec["settings"]["raw"])
    other = verify_run(Path.cwd(), cross, cross_seal)
    baseline = json.loads((cross / "freeze.json").read_text())["inputs"]
    inputs = [
        *files,
        *map(Path, raw),
        *map(Path, other),
        models / "seal.json",
        src / "seal.json",
        cross / "seal.json",
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/revision_crossfit.py"),
        Path("experiments/revision/reattack.py"),
        Path("experiments/revision/splits.py"),
    ]
    for item, digest in baseline.items():
        if item.startswith(str(CROSSFIT)) or item.endswith(".py"):
            if file_sha256(item) != digest:
                raise ValueError("Changed baseline input")
            inputs.append(Path(item))
    layout = dest / "predictions"
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[layout / k / "report.json" for k in assigned],
        output_dirs=[layout],
        settings={
            "primary": "protected",
            "raw": spec["settings"]["raw"],
            "models": seal,
            "workers": workers,
            "keys": sorted(assigned),
            "prior": cross_seal,
        },
    )
    jobs = [
        (k, models / "models" / fold, src / "features", layout / k, cross / "predictions" / k)
        for k, fold in assigned.items()
    ]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(run_one, jobs))
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Predictions", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEST)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--fit-seal", default=SPLIT_FIT)
    parser.add_argument("--crossfit", type=Path, default=PRIOR)
    parser.add_argument("--cross-seal", default=CROSS_SEAL)
    parser.add_argument("--dest", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(
        args.features,
        args.models,
        args.fit_seal,
        args.crossfit,
        args.cross_seal,
        args.dest,
        args.workers,
    )
