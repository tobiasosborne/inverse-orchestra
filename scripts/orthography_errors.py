"""Post-forecast checks of successful edits, collateral errors and ambiguous unisons."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.provenance import file_sha256
from experiments.provenance.history import verify_history

from .duet_data import dump
from .orthography_inputs import CONDITIONS, checked, material, signed, subset
from .orthography_predict import ARMS, SPELL


def collisions(rows, steps):
    """Count simultaneous unisons in the retained population, including larger groups once."""
    if len(rows) < 2:
        return 0, 0
    code = rows[:, 0] * 128 + rows[:, 2]
    order = np.argsort(code)
    equal = np.diff(code[order]) == 0
    different = np.diff(steps[order]) != 0
    return len(np.unique(code[order[:-1][equal]])), len(
        np.unique(code[order[:-1][equal & different]])
    )


def compare(source, target, keys, heard, trace, signatures, letters):
    same = (trace >= 0) & np.all(source[trace] == heard, axis=1)
    real = target[trace[same]]
    written = {label: v[same] for label, v in zip(SPELL, letters, strict=True)}
    totals = Counter()
    for before, after in (("original", "local"), ("local", "proposed")):
        old = written[before]
        new = written[after]
        totals[after + "_changed"] = int(np.sum(old != new))
        totals[after + "_fixed"] = int(np.sum((old != real) & (new == real)))
        totals[after + "_lost"] = int(np.sum((old == real) & (new != real)))
    rows = heard[same]
    totals["unisons"], totals["different_source_names"] = collisions(rows, real)
    totals["different_proposals"] = collisions(rows, written["proposed"])[1]
    truth_changes = np.any(np.diff(keys))
    totals["static"] = int(not truth_changes)
    for name in ("local", "one", "original"):
        prediction = signatures[ARMS.index(name)]
        category = "changing" if truth_changes else "fixed"
        totals[f"{name}_{category}_bars"] = len(keys)
        totals[f"{name}_{category}_correct"] = int(np.sum(keys == prediction))
        totals[f"{name}_{category}_edits"] = int(np.count_nonzero(np.diff(prediction)))
        totals[f"{name}_opposite"] = int(np.sum(keys * prediction < 0))
        totals[f"{name}_enharmonic"] = int(np.sum(abs(keys - prediction) == 12))
    return totals


def run(root, forecast, seal, dest):
    verify_history(Path.cwd(), forecast, seal)
    settings = json.loads((forecast / "freeze.json").read_text())["settings"]
    digest = settings["panel"]
    manifest = signed(root, digest)
    report = {"input": seal, "source": file_sha256(Path(__file__))}
    for role in ("test", "transfer"):
        table = {k: Counter() for k in CONDITIONS}
        for row in subset(root, digest, [role]):
            name = row["key"] + ".npz"
            _, source = material(checked(manifest, root / "inputs" / name))
            with np.load(checked(manifest, root / "answers" / name), allow_pickle=False) as ref:
                keys, target = ref["fifths"], ref["step"]
            with np.load(forecast / "forecasts" / name, allow_pickle=False) as results:
                for k in CONDITIONS:
                    values = (
                        results[k + "_" + field] for field in ("notes", "trace", "keys", "steps")
                    )
                    table[k].update(compare(source, target, keys, *values))
        report[role] = table
    if dest.exists():
        if json.loads(dest.read_text()) != report:
            raise ValueError("Keep the first audit")
    else:
        dump(dest, report)
    print("Error audit", file_sha256(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.forecast, args.seal, args.out)
