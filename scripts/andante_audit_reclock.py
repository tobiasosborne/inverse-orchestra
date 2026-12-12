"""Re-engrave sealed acoustic attacks on a separately sealed clock."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from experiments.conductor import Clock
from scripts.andante_audit import verified
from symphony.quantize import arrange
from symphony.score import Score
from symphony.transcribe import edition


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ledger", "clock"):
        p.add_argument("--" + name, required=True)
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    verified(a.ledger, a.ledger_sha256)
    verified(a.clock, a.clock_sha256)
    old = Score.load(Path(a.ledger))
    clock = Clock.from_dict(json.loads(Path(a.clock).read_text()))
    result = arrange(old.attacks, clock)
    changes = 0
    for before, after in zip(old.attacks, result.attacks, strict=True):
        if before.part != after.part or before != replace(after, chair=before.chair):
            raise ValueError("reclocking changed an acoustic attack or section")
        changes += before.chair != after.chair
    dest = Path(a.output)
    dest.mkdir(parents=True, exist_ok=False)
    report = edition(result, dest)
    report.update(
        input_ledger_sha256=a.ledger_sha256,
        input_clock_sha256=a.clock_sha256,
        input_attacks=len(old.attacks),
        preserved_acoustic_attacks=len(result.attacks),
        reassigned_desks=changes,
    )
    (dest / "edition-report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
