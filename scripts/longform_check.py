"""Re-engrave the chosen map with fixed acoustic attacks and check both exports."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from experiments.conductor import Clock
from experiments.provenance import verify_run
from symphony.quantize import arrange
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump
from .longform_round import DEST, ledgers


def check(dest, seal, out):
    verify_run(Path.cwd(), dest, seal)
    paths = ledgers()
    report = {}
    out.mkdir(parents=True, exist_ok=False)
    for arm, ledger in paths.items():
        path = dest / arm / "clock.json"
        clock = Clock.from_dict(json.loads(path.read_text()))
        ranked = json.loads((path.parent / "alternatives.json").read_text())
        if clock.as_dict() != ranked[0]:
            raise ValueError("Selected clock differs from the first ranked clock")
        earlier = Score.load(ledger)
        score = arrange(earlier.attacks, clock)
        # Simultaneous events are regrouped on the new clock. The regular
        # allocator may change a desk, but cannot change section or sound.
        desks = 0
        for a, b in zip(earlier.attacks, score.attacks, strict=True):
            if a.part != b.part or a != replace(b, chair=a.chair):
                raise ValueError("Acoustic attacks changed")
            desks += a.chair != b.chair
        report[arm] = edition(score, out / arm)
        report[arm]["desk_changes"] = desks
        print(arm, report[arm]["bars"], report[arm]["written"], flush=True)
    dump(out / "validation.json", {"seal": seal, "results": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seal")
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--out", type=Path, default=Path("outputs/longform/validation"))
    args = parser.parse_args()
    check(args.dest, args.seal, args.out)
