"""Seal two independent readings. No reference or previous clock enters inference."""

import argparse
import json
from dataclasses import asdict
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, manifest_digest, verify_run
from experiments.song_clock import analyze
from scripts.song_clock_inputs import read, source

ARMS = ("clock", "uniform", "straight", "no_edits", "no_solo")
TAKES = ("a", "b")


def dump(path, values):
    with path.open("x") as f:
        json.dump(values, f, sort_keys=True, allow_nan=False)
        f.write("\n")


def forecast(label, folder, workers):
    # A newly spawned process reads one observation bundle and no peers.
    _, bundle = source(label)
    d, attacks = read(*bundle)
    before = manifest_digest({"attacks": [asdict(a) for a in attacks]})
    options, controls = analyze(d, attacks, workers=workers)
    controls["no_solo"] = analyze(d, attacks, workers=workers, use_solo=False)[0][0].clock
    clocks = {"clock": options[0].clock, **controls}
    if manifest_digest({"attacks": [asdict(a) for a in attacks]}) != before:
        raise ValueError("Changed attack list")
    folder.mkdir()
    for arm in ARMS:
        path = folder / f"{arm}.json"
        data = clocks[arm].as_dict()
        dump(path, data)
        if Clock.from_dict(json.loads(path.read_bytes())).as_dict() != data:
            raise ValueError("Clock failed serialization check")
    dump(folder / "alternatives.json", [r.as_dict() for r in options])
    dump(
        folder / "report.json",
        {
            "attacks_sha256": before,
            "clock_sha256": file_sha256(folder / "clock.json"),
            "score": options[0].score,
            **options[0].diagnostics,
        },
    )


def run(directory, workers):
    sources = [
        *Path("experiments/song_clock").glob("*.py"),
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
        outputs.extend(
            directory / label / f"{name}.json" for name in (*ARMS, "alternatives", "report")
        )
    run = begin_run(
        Path.cwd(),
        directory,
        inputs=sources,
        outputs=outputs,
        settings={
            "protocol": "independent songs",
            "primary": "clock",
            "alternatives": 5,
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "workers": workers,
        },
    )
    print("Freeze", run.freeze_digest, flush=True)
    for label in TAKES:
        process = get_context("spawn").Process(
            target=forecast, args=(label, directory / label, workers)
        )
        process.start()
        process.join()
        if process.exitcode:
            raise RuntimeError(f"Forecast process failed for {label}")
    seal = run.seal()
    verify_run(Path.cwd(), directory, seal)
    print("Verified forecast seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/song-clock/first"))
    p.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    args = p.parse_args()
    run(args.out, args.workers)
