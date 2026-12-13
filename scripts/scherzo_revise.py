"""Reissue earlier Scherzo decisions with a fixed family of local notation edits."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.provenance import begin_run, verify_run
from experiments.provenance.history import verify_history
from symphony.score import Score
from symphony.transcribe import edition
from symphony.workbench.revisions import WEIGHTS, Revision, revise

from .clock_reprint import sources
from .duet_data import dump

PANEL = Path("benchmarks/festival-receipts.json")
FIRST = Path("outputs/festival/first/3")
POLICIES = {
    "base": None,
    "phase": Revision(rhythm="phase"),
    "lengths": Revision(rhythm="lengths"),
    "joint": Revision(rhythm="phase-lengths"),
    "keys": Revision(rhythm="phase-lengths", spelling="keys"),
    "both": Revision(rhythm="phase-lengths", spelling="both"),
}
READINGS = {name + "-" + policy: name for name in ("integrated", "shorter") for policy in POLICIES}


def write(job):
    path, name, digest, folder = job
    policy = POLICIES[name.partition("-")[2]]
    folder.mkdir()
    original = Score.load(path)
    try:
        version, changes = (
            (original, {}) if policy is None else revise(original, policy, root=Path.cwd())
        )
        dump(folder / "changes.json", changes)
        row = edition(version, folder)
    except (ValueError, ArithmeticError) as exc:
        row = {"failure": str(exc)}
    dump(folder / "attempt.json", row | {"audio": digest, "method": name})
    return name, row


def run(folder, workers):
    record = json.loads(PANEL.read_bytes())["3"]
    forecast = record["read"]
    entries = verify_history(Path.cwd(), FIRST, forecast)
    candidates = {k: FIRST / "predictions" / k / "ledger.json" for k in set(READINGS.values())}
    if not {str(p) for p in candidates.values()} <= entries.keys():
        raise ValueError("Missing sealed original")
    jobs = [
        (candidates[stem], name, record["audio"], folder / "predictions" / name)
        for name, stem in READINGS.items()
    ]
    files = [
        *sources(),
        *candidates.values(),
        Path(__file__),
        WEIGHTS,
        PANEL,
        FIRST / "freeze.json",
        FIRST / "seal.json",
        "symphony/workbench/revisions.py",
        "benchmarks/scherzo-revision.md",
        *(
            path
            for package in ("orthography", "phase_grid", "subdivision", "provenance")
            for path in (Path("experiments") / package).glob("*.py")
        ),
    ]
    frozen = begin_run(
        Path.cwd(),
        folder,
        inputs=files,
        outputs=[row[-1] / "attempt.json" for row in jobs],
        output_dirs=[folder / "predictions"],
        settings={
            "source": forecast,
            "audio": record["audio"],
            "stage": "development",
            "readings": list(READINGS),
            "primary": "shorter-both",
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    (folder / "predictions").mkdir()
    with ProcessPoolExecutor(workers) as pool:
        for name, report in pool.map(write, jobs):
            print(name, report.get("written", report.get("failure")), flush=True)
            if (
                name.endswith("-base")
                and report["digests"]["ledger.json"] != entries[str(candidates[READINGS[name]])]
            ):
                raise ValueError("Original score changed during export")
    sealed = frozen.seal()
    verify_run(Path.cwd(), folder, sealed)
    print("Scherzo revision seal", sealed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = p.parse_args()
    run(args.out, args.workers)
