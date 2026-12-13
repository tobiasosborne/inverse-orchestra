"""Development comparison of timing corrections under previously issued clock hypotheses."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.bridge.sync import Match, synchronize
from experiments.performances.warp import audio, spectrum
from experiments.phase_grid import revise
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.subdivision import revise as fixed_grid
from experiments.values import revise as durations
from symphony.score import Score
from symphony.transcribe import edition

from .clock_reprint import sources
from .corroboration_movement import BASES
from .duet_data import dump
from .subdivision_predict import fixed

ORIGINAL = Path("outputs/corroboration/andante")
PINS = Path("benchmarks/corroboration-movement-first.json")
READINGS = {
    "native": ("native", "base"),
    "native-phase": ("native", "both"),
    "shorter": ("shorter", "base"),
    "shorter-phase": ("shorter", "both"),
    "base": ("single", "base"),
    "length": ("single", "length"),
    "triplets": ("single", "grid"),
    "triplet-length": ("single", "grid-length"),
    "phase": ("single", "phase"),
    "phase-length": ("single", "both"),
    "loose": ("single", "loose"),
    "shared": ("single", "shared"),
    "partner": ("single", "partner"),
    "shifted": ("single", "shifted"),
    "paired": ("one", "both"),
    "preserved": ("keep", "both"),
    "preserved-peer": ("keep", "partner"),
}
PRIMARY = "phase-length"


def correction(score, action, peer=None):
    if action == "base":
        return score, {}
    if action == "length":
        return durations(score, move=False), {}
    if action == "grid":
        return fixed_grid(score)
    if action == "grid-length":
        return revise(score, duration=True, lag=False)
    if action == "phase":
        return revise(score)
    if action == "both":
        return revise(score, duration=True)
    if action == "shared":
        return revise(score, duration=True, pooled=True)
    if action == "loose":
        return revise(score, duration=True, tempo_smoothing=0.0)
    if action in ("partner", "shifted"):
        if peer is None:
            raise ValueError("Missing partner")
        other, warp = peer
        if action == "shifted":
            warp = replace(warp, right=warp.right + 5.0)
        return revise(score, duration=True, peer=(other, warp))
    raise ValueError("Unknown rhythm correction")


def issue(item):
    key, ledger, peer, alignment, reverse, dest, name = item
    act = READINGS[name][1]
    score = Score.load(ledger)
    pair = None
    if act in ("partner", "shifted"):
        with np.load(alignment, allow_pickle=False) as d:
            match = Match(
                d["left"], d["right"], d["trust"], int(d["transpose_right"]), bool(d["accepted"])
            )
        pair = Score.load(peer), match.reversed() if reverse else match
    dest.mkdir()
    try:
        version, diagnosis = correction(score, act, pair)
        fixed(score, version)
        version.validate_evidence(0.135)
        dump(dest / "phase.json", diagnosis)
        result = edition(version, dest)
        if act == "base" and result["digests"]["ledger.json"] != file_sha256(ledger):
            raise RuntimeError("The fixed control did not reproduce its starting ledger")
    except (ValueError, ArithmeticError) as exc:
        result = {"failure": str(exc)}
    dump(dest / "attempt.json", result | {"method": name, "audio": key})
    return dest.parent.parent.name, name, result.get("written", result.get("failure"))


def run(root, workers):
    pins = json.loads(PINS.read_bytes())
    locations = ("dupage", "amsterdam")
    files = [
        *sources(),
        Path(__file__),
        "benchmarks/andante-phase.md",
        PINS,
        "scripts/subdivision_predict.py",
        "scripts/corroboration_movement.py",
        "experiments/bridge/sync.py",
        "experiments/performances/warp.py",
        *(Path("experiments/phase_grid").glob("*.py")),
        *(Path("experiments/subdivision").glob("*.py")),
    ]
    recordings, keys, ledgers = [], [], []
    for city, (label, (path, _, _)) in zip(locations, BASES.items(), strict=True):
        base = ORIGINAL / label
        sealed = verify_run(Path.cwd(), base, pins[city])
        audio_key = file_sha256(path)
        keys.append(audio_key)
        recordings.append(path)
        if json.loads((base / "freeze.json").read_bytes())["settings"]["audio"] != audio_key:
            raise ValueError("Wrong audio")
        required = {k: base / "predictions" / k / "ledger.json" for k, _ in READINGS.values()}
        if not {str(p) for p in required.values()} <= sealed.keys():
            raise ValueError("Missing first reading")
        ledgers.append(required)
        files.extend([base / "seal.json", base / "freeze.json", path, *required.values()])
    route = root / "sync"
    timing = begin_run(
        Path.cwd(),
        route,
        inputs=files,
        outputs=[route / "match.npz", route / "summary.json"],
        settings={"stage": "development", "primary": PRIMARY, "readings": READINGS},
    )
    match, summary = synchronize(*(spectrum(audio(p))[0] for p in recordings))
    dump(route / "summary.json", summary)
    with (route / "match.npz").open("xb") as f:
        np.savez_compressed(f, **vars(match))
    seal = timing.seal()
    checked = verify_run(Path.cwd(), route, seal)
    print("Synchronization", seal, flush=True)
    runs = []
    items = []
    for i, city in enumerate(locations):
        dest = root / city
        stamped = begin_run(
            Path.cwd(),
            dest,
            inputs=[*files, route / "seal.json", *checked],
            outputs=[dest / "predictions" / k / "attempt.json" for k in READINGS],
            output_dirs=[dest / "predictions"],
            settings={
                "stage": "development",
                "primary": PRIMARY,
                "readings": READINGS,
                "synchronization": seal,
                "audio": keys[i],
            },
        )
        runs.append((dest, stamped))
        (dest / "predictions").mkdir()
        for name, (field, _) in READINGS.items():
            items.append(
                (
                    keys[i],
                    ledgers[i][field],
                    ledgers[1 - i][field],
                    route / "match.npz",
                    bool(i),
                    dest / "predictions" / name,
                    name,
                )
            )
    with ProcessPoolExecutor(workers) as pool:
        for record in pool.map(issue, items):
            print(*record, flush=True)
    for dest, stamped in runs:
        pin = stamped.seal()
        verify_run(Path.cwd(), dest, pin)
        print(dest, pin, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    a = p.parse_args()
    run(a.out, a.workers)
