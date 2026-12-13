"""Seal independent phrase counts and control clocks before engraving."""

import argparse
import json
from dataclasses import asdict
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, manifest_digest, verify_run
from experiments.song_clock.phrases import CONTROLS, analyze
from scripts.song_clock_inputs import read, source

ARMS = ("clock", *CONTROLS)
TAKES = ("a", "b")


def dump(path, values):
    with path.open("x") as f:
        json.dump(values, f, sort_keys=True, allow_nan=False)
        f.write("\n")


def forecast(label, folder):
    _, bundle = source(label)
    d, attacks = read(*bundle)
    before = manifest_digest({"attacks": [asdict(a) for a in attacks]})
    reading, controls = analyze(d, attacks)
    if manifest_digest({"attacks": [asdict(a) for a in attacks]}) != before:
        raise ValueError("Changed attack list")
    clocks = {"clock": reading.clock, **controls}
    if tuple(clocks) != ARMS:
        raise ValueError("Unexpected arm list")
    folder.mkdir()
    for arm, clock in clocks.items():
        path = folder / f"{arm}.json"
        data = clock.as_dict()
        dump(path, data)
        if Clock.from_dict(json.loads(path.read_bytes())).as_dict() != data:
            raise ValueError("Clock failed serialization check")
    dump(
        folder / "report.json",
        {
            "attacks_sha256": before,
            "clock_sha256": file_sha256(folder / "clock.json"),
            "score": reading.score,
            **reading.diagnostics,
        },
    )


def run(directory):
    sources = [
        *Path("experiments/song_clock").glob("*.py"),
        *Path("experiments/song_clock/phrases").glob("*.py"),
        "experiments/conductor/clock.py",
        "experiments/conductor/__init__.py",
        "experiments/provenance/__init__.py",
        "experiments/provenance/cache.py",
        "experiments/sections/views.py",
        "experiments/sections/detect.py",
        "orchestra/parts.py",
        "symphony/score.py",
        "symphony/solo.py",
        "scripts/song_clock_inputs.py",
        Path(__file__),
    ]
    outputs = []
    for label in TAKES:
        files, _ = source(label)
        sources.extend(files)
        outputs.extend(directory / label / f"{name}.json" for name in (*ARMS, "report"))
    record = begin_run(
        Path.cwd(),
        directory,
        inputs=sources,
        outputs=outputs,
        settings={
            "protocol": "independent phrase counts",
            "primary": "clock",
            "controls": CONTROLS,
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
    )
    print("Freeze", record.freeze_digest, flush=True)
    for label in TAKES:
        child = get_context("spawn").Process(target=forecast, args=(label, directory / label))
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"Forecast process failed for {label}")
    seal = record.seal()
    verify_run(Path.cwd(), directory, seal)
    print("Verified forecast seal", seal)
    for label in TAKES:
        print(label, file_sha256(directory / label / "clock.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/song-clock/phrases/first"))
    run(parser.parse_args().out)
