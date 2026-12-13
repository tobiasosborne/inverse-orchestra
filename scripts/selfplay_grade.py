"""Recreate the withheld command ledger and room association after forecast publication."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.provenance import file_sha256, verify_run
from experiments.selfplay.measure import score
from experiments.selfplay.studio import events
from scripts.selfplay_audio import synthesize
from scripts.selfplay_forecast import FIRST, METHODS, UNKNOWN


def summarize(results):
    output = {}
    for name in (*METHODS, "matched", "mismatched"):
        scores = []
        for room, methods in results.items():
            key = name
            if name in ("matched", "mismatched"):
                key = "one" if (room == "near") == (name == "matched") else "two"
            scores.append(methods[key])
        values = {
            k: float(np.mean([r[k]["f1"] for r in scores]))
            for k in ("pitch", "section", "strict", "hold")
        }
        output[name] = values
        print(
            name,
            *[round(d["section"]["f1"], 4) for d in scores],
            {k: round(v, 4) for k, v in values.items()},
        )
    return output


def grade(forecast_seal, run, out):
    if out.exists():
        raise FileExistsError(out)
    outputs = verify_run(Path.cwd(), run, forecast_seal)
    lock = json.loads((run / "freeze.json").read_text())
    audio = verify_run(Path.cwd(), UNKNOWN, lock["settings"]["audio_seal"])
    keys, teacher = synthesize(None)
    if set(keys.values()) != set(audio.values()) or set(outputs) != {
        str(run / (h + ".npz")) for h in keys.values()
    }:
        raise ValueError("The independently regenerated audio or forecasts differ")
    ref = np.array(events(teacher))
    results = {}
    for room, h in keys.items():
        with np.load(run / (h + ".npz"), allow_pickle=False) as data:
            if set(data.files) != set(METHODS):
                raise ValueError("Incomplete panel")
            if not np.array_equal(data["single"][:, :3], data["replace"][:, :3]):
                raise ValueError("Different event inventory")
            results[room] = {name: score(ref, data[name]) for name in METHODS}
    summary = summarize(results)
    verify_run(Path.cwd(), run, forecast_seal)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(
            {
                "seal": forecast_seal,
                "keys": keys,
                "reference": len(ref),
                "results": results,
                "averages": summary,
            },
            f,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    print("Grade", file_sha256(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_seal")
    parser.add_argument("--run", type=Path, default=FIRST)
    parser.add_argument("--out", type=Path, default=Path("outputs/selfplay/grade.json"))
    args = parser.parse_args()
    grade(args.prediction_seal, args.run, args.out)
