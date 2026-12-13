"""Reissue anonymous predictions through the unmodified score and part exporters."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.orthography import load, propose, rekey
from experiments.provenance import file_sha256
from experiments.provenance.history import verify_history
from symphony.engraving import audit_publication, publish
from symphony.engraving.pitch import STEPS
from symphony.score import Attack, Bar, Chair, Score, Written

from .orthography_inputs import material, simulate, subset
from .orthography_predict import neutral, path


def exercise():
    """A transposing clarinet and cello change key under one tied viola note."""
    bars, attacks, notes = [], [], []

    def add(t, d, p, c):
        notes.append(Written(len(attacks), t, t + d))
        attacks.append(Attack(t / 48, (t + d) / 48, p, Chair(c), 75, 0.9, 0.9))

    for j, key in enumerate([2] * 18 + [-3] * 18):
        t = j * 96
        bars.append(Bar(t, t + 96, 4, 4, 1, "minor"))
        root = (7 * key + 6) % 12 - 6
        for i, k in enumerate([0, 2, 4, 5, 7, 9, 11, 12]):
            add(t + i * 12, 12, 72 + root + k, 2)
        add(t, 48, 48 + root, 10)
        add(t + 48, 48, 55 + root, 10)
    add(18 * 96 - 24, 48, 64, 9)
    return Score(tuple(bars), ((0, 0.0), (3456, 72.0)), tuple(attacks), tuple(notes))


def selected(root, forecast, seal, role):
    """Shortest disturbed example with a predicted change, irrespective of grade."""
    choices = []
    for row in subset(root, seal, [role]):
        file = forecast / "forecasts" / (row["key"] + ".npz")
        with np.load(file, allow_pickle=False) as data:
            if np.any(np.diff(data["disturbed_keys"][-1])):
                choices.append((len(data["disturbed_notes"]), file))
    return min(choices)[1]


def audit(score, dest, workers):
    publish(score, dest, title="Orthography audit", workers=workers, part_musicxml=True)
    checked = audit_publication(score, dest)
    print(
        dest,
        len(score.bars),
        len(score.notes),
        len(checked["players"]),
        file_sha256(dest / "audit.json"),
        flush=True,
    )


def run(root, forecast, seal, checkpoint, out, workers):
    verify_history(Path.cwd(), forecast, seal)
    settings = json.loads((forecast / "freeze.json").read_text())["settings"]
    model = load(checkpoint, settings["checkpoint"])
    out.mkdir(parents=True, exist_ok=False)
    score = rekey(exercise(), model)
    if [m.fifths for m in score.bars] != [2] * 18 + [-3] * 18:
        raise ValueError("Unexpected key path for the modulation exercise")
    audit(score, out / "modulation", workers)
    for role in ("test", "transfer"):
        f = selected(root, forecast, settings["panel"], role)
        data, _ = simulate(*material(root / "inputs" / f.name), "disturbed")
        score = rekey(neutral(data), model)
        keys = np.array(path(score))
        letters = np.array([STEPS.index(note[0]) for note in propose(score, model)])
        with np.load(f, allow_pickle=False) as issued:
            if (
                not np.array_equal(keys[0], issued["disturbed_keys"][-1])
                or not np.array_equal(keys[1], issued["disturbed_mode"][-1])
                or not np.array_equal(letters, issued["disturbed_steps"][-1])
            ):
                raise ValueError("Forecast did not reproduce")
        audit(score, out / role, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("seal")
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 6))
    args = p.parse_args()
    run(args.root, args.forecast, args.seal, args.model, args.out, args.workers)
