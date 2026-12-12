"""Re-assign ticks at fixed acoustic proposals, chairs and first-pass clocks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.conductor import Clock
from symphony.placement import place
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump
from .symphony_editions import ledgers


def compare(job):
    ledger, destination = job
    attempt = json.loads(ledger.with_name("attempt.json").read_text())
    clock = Clock.from_dict(attempt["clock"])
    original = Score.load(ledger)
    candidate, audit = place(original.attacks, clock)
    if original.attacks != candidate.attacks or original.clock != candidate.clock:
        raise ValueError("Placement changed its fixed inputs")
    report = edition(candidate, destination)
    dump(destination / "decisions.json", {"placement": audit, "edition": report})
    return {
        "proposed": len(original.attacks),
        "original": len(original.notes),
        "reassigned": len(candidate.notes),
        "changed_locations": len(audit["relocated"]),
        "maximum_error": audit["maximum_seconds"],
        "ledger": report["digests"]["ledger.json"],
    }


def main(out, workers):
    inputs = ledgers()
    out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reports = list(pool.map(compare, [(p, out / str(i)) for i, p in enumerate(inputs, 1)]))
    ledgers()
    dump(out / "report.json", {"movements": reports})
    for i, record in enumerate(reports, 1):
        print(i, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/symphony/reassigned"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    main(args.out, args.workers)
