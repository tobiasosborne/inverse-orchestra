"""Measure fixed-time singing decisions. Only this stage opens held-out F0 contours."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from experiments.singing import FRAMES
from experiments.singing.measure import metrics, tally
from experiments.singing.read import METHODS, voiced

from .duet_data import dump
from .singing_data import Stem, target
from .singing_round import DECISION, ROOT

LOCK = Path("benchmarks/singing-seal.json")


def cohort(row):
    voice = row["voice"]
    if voice is None:
        return "instrumental", row["bed"]
    name = voice["corpus"]
    group = voice["name"] if name == "cantoria" else voice["singer"]
    level = {None: "solo", 0: "equal", -6: "quiet"}[row["gain"]]
    return name + "_" + level, group


def report(rows, guesses, cuts):
    sums = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(5, int))))
    for h, row in rows.items():
        subset, group = cohort(row)
        gold = target(row)
        with np.load(guesses[h], allow_pickle=False) as data:
            if set(data.files) != set(METHODS):
                raise ValueError("Missing or unknown comparison")
            for name in METHODS:
                track = data[name]
                if track.shape != (2, FRAMES) or not np.isfinite(track).all():
                    raise ValueError("Unexpected melody")
                guess = voiced(track, cuts[name]["cut"])
                sums[subset][name][group] += tally(gold, guess)
    out = {}
    for subset, methods in sums.items():
        out[subset] = {}
        for name, groups in methods.items():
            individual = {key: metrics(v) for key, v in groups.items()}
            out[subset][name] = {
                "groups": individual,
                "pooled": metrics(sum(groups.values())),
                "macro": {
                    metric: np.mean([record[metric] for record in individual.values()])
                    for metric in ("pitch_f1", "voicing_f1", "conditional_pitch", "false_alarm")
                },
            }
    return out


def grade(forecast, dest):
    record = json.loads(LOCK.read_text())
    predictions = verify_run(Path.cwd(), forecast, record["forecasts"])
    verify_run(Path.cwd(), DECISION, record["calibration"])
    trial = ROOT / "test"
    verify_run(Path.cwd(), trial, record["test_audio"])
    cfg = DECISION / "calibration.json"
    cuts = json.loads(cfg.read_text())["methods"]
    path = trial / "study.json"
    rows = json.loads(path.read_text())
    guesses = {Path(p).stem: p for p in predictions}
    if set(rows) != set(guesses) or len(guesses) != record["windows"]:
        raise ValueError("The test ledger does not match the sealed predictions")
    curves = {Stem(**r["voice"]).curve for r in rows.values() if r["voice"] is not None}
    write = dest / "scores.json"
    frozen = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            *guesses.values(),
            *curves,
            path,
            cfg,
            LOCK,
            Path(__file__),
            "scripts/singing_data.py",
            "experiments/singing/read.py",
            "experiments/singing/measure.py",
        ],
        outputs=[write],
        settings={
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "predictions": record["forecasts"],
        },
    )
    scores = report(rows, guesses, cuts)
    dump(write, scores)
    sig = frozen.seal()
    verify_run(Path.cwd(), dest, sig)
    for subset, methods in sorted(scores.items()):
        field = "false_alarm" if subset == "instrumental" else "pitch_f1"
        print(subset, field, {k: round(v["macro"][field] * 100, 2) for k, v in methods.items()})
    print("Grade seal", sig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=Path("outputs/singing/first"))
    p.add_argument("--out", type=Path, default=Path("outputs/singing/grade"))
    args = p.parse_args()
    grade(args.predictions, args.out)
