"""Locate post-grading gains and losses by sounding contact and written length."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.provenance import manifest_digest
from experiments.provenance.history import verify_history
from experiments.values.choices import options
from experiments.values.pulse import subdivision
from orchestra.corpus import SPLIT
from symphony.score import PPQ, Score

from .values_labels import ROOT, measure_labels, pairs, panel


def inspect(root, seal, quartet=False):
    files = verify_history(Path.cwd(), root, seal)
    # This digest stays stable across output directories and machine timings.
    outputs = {
        Path(k).relative_to(root / "predictions").as_posix(): v
        for k, v in files.items()
        if Path(k).is_relative_to(root / "predictions")
    }
    print(len(outputs), "prediction files", manifest_digest(outputs))
    if quartet:
        return
    methods = ("base", "release", "next", "fixed", "duration", "full")
    summary = Counter()
    for path, key in panel(SPLIT["test"]):
        source = Score.load(ROOT / "predictions" / key / "joint" / "ledger.json")
        refs, lengths, scale = measure_labels(path, source)
        i, j = pairs(source, refs)
        current = root / "predictions" / "joint" / key
        scores = [source, *(Score.load(current / m / "ledger.json") for m in methods[1:])]
        values = [{n.attack: n.stop - n.start for n in score.notes} for score in scores]
        bank = options(source, *subdivision(source))
        labels = np.zeros(len(source.notes))
        labels[i] = lengths[j] * scale
        available = np.logical_or.reduceat(bank.ticks == labels[bank.rows], bank.first)
        for k, q in zip(i, j, strict=True):
            attack = source.notes[k].attack
            event = source.attacks[attack]
            contact = (event.end - event.start) / (refs[q, 1] - refs[q, 0])
            duration = lengths[q]
            row = np.array([1, *(v[attack] == labels[k] for v in values), available[k]], int)
            for group in (
                "all",
                event.chair.part.family,
                "short contact" if contact < 0.5 else "long contact" if contact > 1.2 else "middle",
                "below quarter"
                if duration < PPQ
                else "quarter"
                if duration == PPQ
                else "above quarter",
            ):
                summary[group] += row
    print("group,total", *methods, "available", sep=",")
    for group, counts in sorted(summary.items()):
        print(group, *counts, sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("seal")
    p.add_argument("--quartet", action="store_true")
    args = p.parse_args()
    inspect(args.out, args.seal, args.quartet)
