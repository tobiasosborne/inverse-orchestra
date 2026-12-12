"""Measure timbre transfer on the development panel without continuity or desk search."""

import argparse
from pathlib import Path

import numpy as np

from experiments.chamber.listening import Listening
from experiments.chamber.trajectory import chairs, support
from experiments.portfolio.classifier import METHODS, design, predict
from experiments.portfolio.exercises import SECTIONS
from experiments.provenance import verify_run
from symphony.score import Attack

from .chamber_data import DEVELOPMENT, panels, roster, waveform
from .chamber_metrics import grade_attacks, summarize_panel
from .chamber_reference import load_reference
from .duet_data import dump


def diagnose(d, roster, weights):
    seats = chairs(SECTIONS)
    column = [SECTIONS.index(c.section) for c in seats]
    raw, mean, off = support(d, seats)
    x = design(d)
    heads = {k: predict(x, weights[k])[:, column] for k in METHODS}
    opinion = np.maximum(mean, 1.0e-5) ** 0.60 * heads["mixed"] ** 0.40
    for name, p in {"native": raw, "votes": mean, **heads, "combined": opinion}.items():
        for key, selected in (("open", SECTIONS), ("assisted", roster)):
            valid = np.array([c.section in selected for c in seats])
            scores = np.where(valid, p * np.exp(-4 * (off > 0)), 0.0)
            answer = scores.argmax(axis=1)
            yield (
                f"{key}_{name}",
                tuple(
                    Attack(a, b, int(note), seats[j], 70, 1.0, 1.0)
                    for (a, b, note), j in zip(d["notes"], answer, strict=True)
                ),
            )


def run(fit, seal, out):
    if out.exists():
        raise FileExistsError(out)
    verify_run(Path.cwd(), fit, seal)
    with np.load(fit / "linear.npz", allow_pickle=False) as data:
        weights = dict(data)
    study = {}
    listen = Listening()
    rows = panels()["dev"]
    for row in rows:
        d = listen.read(waveform(row), row["files"][0]["sha256"])
        decisions = dict(diagnose(d, roster(row), weights))
        reference = load_reference(row, DEVELOPMENT)
        for key, events in decisions.items():
            study.setdefault(key, {})[row["id"]] = grade_attacks(events, reference)
    results = {}
    for key, grades in sorted(study.items()):
        baseline = study[key.split("_")[0] + "_native"]
        summary = summarize_panel(grades, rows, control=baseline)
        results[key] = summary
        print(
            key,
            round(100 * summary["work_balanced"]["section100"]["mean_f1"], 2),
            round(100 * summary["pooled"]["section100"]["f1"], 2),
        )
    verify_run(Path.cwd(), fit, seal)
    dump(out, {"development": True, "model_seal": seal, "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--fit", type=Path, default=Path("runs/portfolio/heads"))
    p.add_argument("--out", type=Path, default=Path("outputs/portfolio/development.json"))
    args = p.parse_args()
    run(args.fit, args.seal, args.out)
