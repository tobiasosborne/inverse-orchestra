"""Judge the preserved predictions against a different take, pitch, dynamic or instrument."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from experiments.colours.material import acquire, audio, recordings
from experiments.colours.score import distance, measure
from experiments.provenance import verify_run
from scripts.colours_predict import RUN, command, tasks


def summarize(rows):
    results = {}
    for label in sorted({r["label"] for r in rows}):
        subset = [r["arms"] for r in rows if r["label"] == label]
        report = {"n": len(subset)}
        for name in subset[0]:
            report[name] = {}
            for key in subset[0][name]:
                values = np.array([r[name][key] for r in subset])
                control = np.array([r["fallback"][key] for r in subset])
                report[name][key] = {
                    "mean": float(values.mean()),
                    "median": float(np.median(values)),
                    "wins": int((values < control).sum()),
                }
        results[label] = report
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_seal")
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=Path("outputs/colours/grade.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output destination to retain the first grades.")
    verify_run(Path.cwd(), args.run, args.prediction_seal)
    source = recordings(False)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(acquire, source))
    order = {c: i for i, c in enumerate(tasks())}
    rows = []
    for row in source:
        spec = {"short": row.short, "roll": row.source == "roll"}
        target = measure(audio(row), **spec)
        with np.load(args.run / f"{order[command(row)]:03}.npz") as waves:
            results = {k: distance(target, measure(waves[k], **spec)) for k in waves.files}
        label = row.instrument + "_" + ("short" if row.short else row.split)
        rows.append(
            {
                "sha256": row.sha256,
                "label": label,
                "pitch": row.pitch,
                "velocity": row.velocity,
                "arms": results,
            }
        )
    summary = summarize(rows)
    verify_run(Path.cwd(), args.run, args.prediction_seal)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(
            {"seal": args.prediction_seal, "summary": summary, "individual": rows},
            f,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    for key, report in summary.items():
        print(key, report["n"])
        for arm in report:
            if arm != "n":
                print(" ", arm, {k: round(v["mean"], 4) for k, v in report[arm].items()})


if __name__ == "__main__":
    main()
