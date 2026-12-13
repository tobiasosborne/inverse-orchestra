"""One anonymous orchestral recording to the original panel and new independent clock checks."""

import argparse
import traceback
from dataclasses import asdict
from functools import cached_property
from pathlib import Path

from experiments.chamber.length import interpret
from experiments.metre_rank import Model, rank
from experiments.provenance import file_sha256
from experiments.pulse_policy import choose
from experiments.sections.views import Views
from experiments.time_repair import repair
from experiments.values import revise
from symphony.movement import READINGS, Draft, describe, revalue
from symphony.placement import place
from symphony.transcribe import edition

from .movement_read import analyze, dump, write_audit
from .movement_read import sources as base_sources

RANKER = Path("runs/metre-rank/fit/all.npz")
EXPECTED = "09587da4fe5b4aed8e760c99b3f0fd73708282e7c1a14e90aea80db6368473a3"
AUDIO = Path("inbox/performance.wav")
OUTPUT = Path("predictions")
CACHE = Path("runs/sections/acoustic")
MODES = {
    "rank": ("rank", "original"),
    "rank-shorter": ("rank", "shorter"),
    "repair": ("repair", "original"),
    "cautious": ("cautious", "original"),
    "cautious-shorter": ("cautious", "shorter"),
}


def roster():
    return {k: asdict(r) for k, r in READINGS.items()} | {
        k: {"pulse": pulse, "scale": unit, "hearing": "joint", "desks": "fixed"}
        for k, (pulse, unit) in MODES.items()
    }


def sources():
    files = set(base_sources())
    files.update(("scripts/concert_read.py", str(RANKER)))
    for package in ("metre_rank", "pulse_policy", "time_repair"):
        files.update(str(p) for p in (Path("experiments") / package).glob("*.py"))
    return sorted(files)


class Panel:
    def __init__(self, movement):
        self.movement = movement

    @cached_property
    def main(self):
        return self.movement.draft("integrated")

    @property
    def seed(self):
        return self.movement.integrated[0][0]

    @cached_property
    def rank(self):
        if file_sha256(RANKER) != EXPECTED:
            raise ValueError("Ranker weights changed")
        choices = rank(
            self.movement.pulses,
            self.main.score.attacks,
            seed=self.seed,
            model=Model.load(RANKER),
            limit=5,
        )
        return choices[0].clock, {
            "alternatives": [describe(r.clock) for r in choices],
            "margin": choices[0].margin if len(choices) > 1 else None,
        }

    @cached_property
    def repair(self):
        return repair(self.seed, self.main.score.attacks, self.movement.pulses)

    @cached_property
    def cautious(self):
        return choose(self.seed, *self.repair, restrict=True, subdivision=True)

    def draft(self, name):
        if name == "integrated":
            return self.main
        if name in READINGS:
            return self.movement.draft(name)
        pulse, scale = MODES[name]
        raw, info = getattr(self, pulse)
        grid = revalue(raw, scale)
        attacks = self.main.score.attacks
        score, placements = place(attacks, grid, keep_desks=True, separate_releases=True)
        score = interpret(revise(score, move=False))
        score.validate_evidence(placements["tolerance_seconds"])
        if score.attacks != attacks:
            raise ValueError("The clock changed acoustic assignments")
        return Draft(
            score,
            {
                "choice": name,
                "published": describe(grid),
                "clock": grid.as_dict(),
                "placement": placements,
                "diagnostics": info,
            },
        )


def run(digest, device, workers):
    if file_sha256(AUDIO) != digest or any(OUTPUT.iterdir()) or any(CACHE.iterdir()):
        raise ValueError("Start once, from the frozen anonymous audio")
    movement = analyze(AUDIO, Views(), device=device, workers=workers)
    panel = Panel(movement)
    write_audit(movement.evidence.audit, OUTPUT / "evidence.json.gz")
    dump(OUTPUT / "unit-priors.json", movement.conventions())
    for name in roster():
        path = OUTPUT / name
        path.mkdir()
        try:
            draft = panel.draft(name)
            dump(path / "analysis.json", draft.report)
            result = edition(draft.score, path)
            print(name, result["written"], result["bars"], flush=True)
        except Exception as exc:  # noqa: BLE001 - preserve partial failures without changing arms
            traceback.print_exc()
            result = {"failure": repr(exc)}
        dump(path / "attempt.json", result | {"method": name, "audio": digest})
    if file_sha256(AUDIO) != digest:
        raise ValueError("Audio changed while processing")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("digest")
    p.add_argument("device", choices=("cpu", "cuda"))
    p.add_argument("workers", type=int, choices=range(1, 7))
    args = p.parse_args()
    run(args.digest, args.device, args.workers)
