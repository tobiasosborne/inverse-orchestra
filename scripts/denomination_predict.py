"""Seal predictions on anonymous normalized events without reading test labels."""

import json
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.denomination import DEFAULT, UNITS, Model, infer, rescale
from experiments.provenance import begin_run

RUN = Path("outputs/denomination/first")
PANELS = ("test", "transfer")
EVENTS = Path("runs/denomination/events")
PREDICTIONS = RUN / "predictions.json"


def predict(events):
    model = Model.load()
    result = {}
    for path in events:
        with np.load(path) as data:
            n, times, heard = int(data["n"]), data["times"], data["heard"]
        q = np.arange(len(times), dtype=float)
        bars = q[::n]
        clock = Clock(times, q, bars, ((n, 4),) * (len(bars) - 1))
        answer = infer(clock, heard, model=model).as_dict()
        for d in UNITS:
            alternative = rescale(clock, d)
            if infer(alternative, heard, model=model).as_dict() != answer:
                raise RuntimeError("The initial denominator changed the prediction")
        result[str(path.relative_to(EVENTS))] = answer
    return result


def main():
    events = sorted(p for split in PANELS for p in (EVENTS / split).glob("*.npz"))
    if any(not any(p.parent.name == split for p in events) for split in PANELS):
        raise ValueError("Prepare both panels first")
    sources = [
        *Path("experiments/denomination").glob("*.py"),
        *Path("scripts").glob("denomination_*.py"),
        "benchmarks/denomination.md",
        "experiments/conductor/clock.py",
    ]
    run = begin_run(
        Path.cwd(),
        RUN,
        inputs=[DEFAULT, *sources, *events],
        outputs=[PREDICTIONS],
        settings={"units": UNITS, "panels": PANELS},
    )
    result = predict(events)
    with PREDICTIONS.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
    print("Predictions", len(result), "seal", run.seal())


if __name__ == "__main__":
    main()
