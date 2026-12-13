"""Generate and freeze all candidate residual comparisons before grading."""

import argparse
import json
import resource
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from experiments.chamber.listening import Listening
from experiments.provenance import begin_run, verify_run
from experiments.revision import proposals
from experiments.revision.audition import Audition, Controls, Study, score_edits
from experiments.revision.candidates import Edit
from experiments.revision.challenge import CONTROLS, compare, design, stimulus
from experiments.revision.tone import RATE

from .duet_data import dump
from .revision_data import CROSSFIT, DIGEST, _attack, panel, paths, read
from .revision_paired import SEED, script_files

BANK = Path("runs/revision/bank")
MASKS = ("joint", "spectral", "signed", "shift", "wrong")


def inputs(listener, items):
    files = [
        *script_files(),
        CROSSFIT / "seal.json",
        Path("experiments/revision/audition.py"),
        Path("experiments/revision/candidates.py"),
        Path("scripts/revision_data.py"),
        Path("scripts/revision_bank.py"),
        Path("scripts/chamber_data.py"),
        Path("experiments/conductor/clock.py"),
        Path("experiments/chamber/listening.py"),
        Path("experiments/sections/views.py"),
        Path("experiments/provenance/cache.py"),
    ]
    for key, wav in items.items():
        files.extend(paths(key, wav, listener))
    return files


def solve(job):
    key, wav, folder, arm = job
    origin = time.monotonic()
    score, y, d, _ = read(key, wav)
    edits = proposals(score, d)
    notes = score.attacks
    x, players, _ = stimulus(y, notes, arm)
    info = score_edits(x, notes, players, edits, CONTROLS[arm], alone=arm == "alone")
    data = {"scores": [a.as_dict() for a in info.trials]}
    if arm == "joint":
        data["edits"] = [asdict(e) for e in edits]
        data["controls"] = [None if x is None else asdict(x) for x in info.parameters]
        data["players"] = players.as_dict()
        data["samples"] = len(y)
        print(key[:9], Counter(e.kind for e in edits), flush=True)
    if arm in MASKS:
        probes = design(notes, len(y) / RATE, SEED)
        data["probes"] = [asdict(p) for p in probes]
        data["masked"] = compare(y, notes, probes, arm)
    data["elapsed_s"] = time.monotonic() - origin
    data["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dump(folder / key / (arm + ".json"), data)


def load(folder, key, arm):
    path = folder / "trials" / key
    base = json.loads((path / "joint.json").read_text())
    data = base if arm == "joint" else json.loads((path / (arm + ".json")).read_text())
    edits = tuple(
        Edit(**{**e, "indices": tuple(e["indices"]), "notes": tuple(map(_attack, e["notes"]))})
        for e in base["edits"]
    )
    trials = tuple(
        Audition(**{**e, "controls": tuple(Controls(**p) for p in e["controls"])})
        for e in data["scores"]
    )
    if len(trials) != len(edits):
        raise ValueError("Mismatched candidate count")
    replay = tuple(None if p is None else Controls(**p) for p in base["controls"])
    return edits, Study(trials, replay, CONTROLS[arm])


def run(dest, workers):
    items = panel()
    base = dest / "trials"
    jobs = [(key, wav, base, arm) for arm in CONTROLS for key, wav in items.items()]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs(Listening(), items),
        outputs=[base / k / (arm + ".json") for k, _, _, arm in jobs],
        output_dirs=[base],
        settings={
            "crossfit": DIGEST,
            "arms": list(CONTROLS),
            "workers": workers,
            "fit": 0.35,
            "evaluation_start": 0.5,
            "audio": sorted(items),
        },
    )
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(solve, jobs)):
            if (i + 1) % 10 == 0:
                print(i + 1, round(time.monotonic() - start, 1), flush=True)
    seal = trial.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Bank seal", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=BANK)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.dest, args.workers)
