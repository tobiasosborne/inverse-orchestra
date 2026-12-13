"""Freeze two existing anonymous acoustic runs and seal the first revised clocks."""

import argparse
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, manifest_digest, verify_run
from experiments.sections.views import PRIMARY, Views
from experiments.time_repair import repair
from symphony.score import Score

# Paths and content IDs only bind the authorized inputs to the frozen run.
# Neither the locations nor their names enter the clock model.
INPUTS = (
    (
        "a",
        "outputs/classical/integrated",
        "runs/classical/observations",
        "98eb565d0dff1b0babd0376997c05d1ed0cad8cae5807aa71d9429d4082dba1f",
    ),
    (
        "b",
        "outputs/movement/andante/predictions/integrated",
        "runs/sections/acoustic",
        "16f9e387236d87991eef900f444cb7ae5e8d109ef4cc0a5d75c2caefd2558035",
    ),
)


def dump(path, values):
    with path.open("x") as f:
        json.dump(values, f, sort_keys=True, allow_nan=False)
        f.write("\n")


def observations(views, key):
    arrays = views.load(PRIMARY, key)
    return {name: arrays[name] for name in ("beat", "env")}


def predict(root, data, out):
    # The ledger is used strictly as a collection of acoustic attack objects.
    attacks = Score.load(root / "ledger.json").attacks
    clock = Clock.from_dict(json.loads((root / "analysis.json").read_bytes())["clock"])
    before = manifest_digest({"attacks": [asdict(a) for a in attacks]})
    revised, report = repair(clock, attacks, data)
    if before != manifest_digest({"attacks": [asdict(a) for a in attacks]}):
        raise ValueError("Changed attack ledger")
    out.mkdir()
    dump(out / "clock.json", revised.as_dict())
    restored = Clock.from_dict(json.loads((out / "clock.json").read_bytes()))
    if restored.as_dict() != revised.as_dict():
        raise ValueError("Clock serialization changed the solution")
    report.update(attacks_sha256=before, clock_sha256=file_sha256(out / "clock.json"))
    dump(out / "report.json", report)


def run(directory):
    sources = [
        Path(__file__),
        *sorted(Path("experiments/time_repair").glob("*.py")),
        "experiments/conductor/__init__.py",
        "experiments/conductor/clock.py",
        "experiments/conductor/acoustics.py",
        "experiments/metre_rank/phrases.py",
        "experiments/sections/views.py",
        "experiments/provenance/cache.py",
        "experiments/provenance/__init__.py",
        "symphony/score.py",
        "orchestra/parts.py",
    ]
    outputs = []
    items = []
    for label, base, folder, key in INPUTS:
        root = Path(base)
        views = Views(directory=Path(folder), views=(PRIMARY,))
        sources.extend((root / "ledger.json", root / "analysis.json", views.path(PRIMARY, key)))
        outputs.extend((directory / label / "clock.json", directory / label / "report.json"))
        items.append((root, views, key, directory / label))
    trial = begin_run(
        Path.cwd(),
        directory,
        inputs=sources,
        outputs=outputs,
        settings={
            "protocol": "anonymous pulse repair",
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
    )
    print("Freeze", trial.freeze_digest, flush=True)
    for root, views, key, out in items:
        predict(root, observations(views, key), out)
    seal = trial.seal()
    verify_run(Path.cwd(), directory, seal)
    print("Verified seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/time-repair/first"))
    run(p.parse_args().out)
