"""Re-engrave frozen readings while allowing different subdivisions within the same pulse."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.provenance import begin_run, verify_run
from experiments.subdivision import revise
from experiments.values import revise as legacy
from symphony.score import Score
from symphony.transcribe import edition

from .clock_reprint import sources
from .duet_data import dump
from .gatescore_observe import entries

OBSERVATIONS = Path("outputs/corroboration/andante")
SEALS = Path("benchmarks/corroboration-movement-first.json")
MAIN = ("original", "desk", "common", "no_context", "onsets", "legacy")
OTHER = {
    "native": "native",
    "native-desk": "native",
    "count": "single",
    "count-desk": "single",
    "values": "single-values",
    "values-desk": "single-values",
    "paired": "one",
    "paired-desk": "one",
    "paired-values": "one-values",
    "paired-values-desk": "one-values",
    "preserve-desk": "keep",
}
PANEL = {**{name: "shorter" for name in MAIN}, **OTHER}


def read(score, policy):
    if policy == "legacy":
        return legacy(score, move=True), {"scope": "ensemble phase and lengths"}
    if policy == "desk" or policy.endswith("-desk"):
        return revise(score)
    if policy == "no_context":
        return revise(score, transition=0)
    if policy == "common":
        return revise(score, pooled=True)
    if policy == "onsets":
        return revise(score, lengths=False)
    return score, {"scope": "unchanged"}


def fixed(source, result):
    if (
        source.clock != result.clock
        or source.attacks != result.attacks
        or source.bars != result.bars
        or {n.attack for n in source.notes} != {n.attack for n in result.notes}
    ):
        raise ValueError("A subdivision altered the source, the clock or its event inventory")


def issue(job):
    ledger, policy, folder, key = job
    score = Score.load(ledger)
    try:
        reading, report = read(score, policy)
        fixed(score, reading)
        row = edition(reading, folder)
    except (ValueError, ArithmeticError) as exc:
        row = {"failure": str(exc)}
        report = {"failure": type(exc).__name__}
    folder.mkdir(parents=True, exist_ok=True)
    dump(folder / "rhythm.json", report)
    dump(folder / "attempt.json", row | {"method": policy, "audio": key})
    return policy, report.get("moved", 0), row.get("failure")


def dependencies():
    return [
        *sources(),
        Path(__file__),
        "scripts/gatescore_observe.py",
        "benchmarks/subdivision.md",
        *Path("experiments/subdivision").glob("*.py"),
        *Path("experiments/provenance").glob("*.py"),
    ]


def concerts(root):
    seals = json.loads(SEALS.read_bytes())
    for name, city in (("left", "dupage"), ("right", "amsterdam")):
        folder = OBSERVATIONS / name
        seal = seals[city]
        files = verify_run(Path.cwd(), folder, seal)
        key = json.loads((folder / "freeze.json").read_bytes())["settings"]["audio"]
        dest = root / city
        jobs = []
        for policy, base in PANEL.items():
            ledger = folder / "predictions" / base / "ledger.json"
            if str(ledger) not in files:
                raise ValueError("Missing complete source edition")
            jobs.append((ledger, policy, dest / "predictions" / policy, key))
        yield (
            dest,
            jobs,
            [SEALS, folder / "seal.json", folder / "freeze.json"],
            {
                "source": seal,
                "stage": "development",
                "audio": key,
                "primary": "desk",
                "readings": PANEL,
            },
        )


def ensembles(root):
    for name in ("chamber", "live"):
        tracks = entries(name == "live")
        dest = root / name
        jobs = [
            (ledger, policy, dest / "predictions" / key / policy, key)
            for key, (ledger, _) in tracks.items()
            for policy in MAIN
        ]
        yield (
            dest,
            jobs,
            [],
            {
                "corpus": name,
                "keys": sorted(tracks),
                "methods": MAIN,
                "stage": "development",
                "primary": "desk",
            },
        )


def run(root, workers):
    with ProcessPoolExecutor(workers) as pool:
        for folder, jobs, extra, settings in (*concerts(root), *ensembles(root)):
            frozen = begin_run(
                Path.cwd(),
                folder,
                inputs=[*dependencies(), *extra, *(j[0] for j in jobs)],
                outputs=[j[2] / "attempt.json" for j in jobs],
                output_dirs=[folder / "predictions"],
                settings=settings,
            )
            status = list(pool.map(issue, jobs))
            seal = frozen.seal()
            verify_run(Path.cwd(), folder, seal)
            print(
                folder,
                seal,
                "editions",
                len(status),
                "edits",
                sum(r[1] for r in status),
                "failures",
                [r for r in status if r[-1]],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = p.parse_args()
    run(args.out, args.workers)
