"""Synchronize two independently sealed performances, with no external timing reference."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.performances.counts import reconcile, transfer
from experiments.performances.warp import align, audio, spectrum
from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.movement import describe, revalue
from symphony.score import Score
from symphony.transcribe import edition

from .clock_reprint import sources, write
from .duet_data import dump

METHODS = ("native", "other", "joint", "large")
MODULES = [Path(__file__), *sorted(Path("experiments/performances").glob("*.py"))]


def issued(path, folder, seal):
    files = verify_run(Path.cwd(), folder, seal)
    declaration = folder / "freeze.json"
    cfg = json.loads(declaration.read_bytes())["settings"]
    if file_sha256(path) != cfg["audio"]:
        raise ValueError("Waveform does not correspond to this run")
    d = folder / "predictions" / cfg["primary"]
    targets = [d / k for k in ("ledger.json", "analysis.json", "attempt.json")]
    if not {str(p) for p in targets} <= files.keys():
        raise ValueError("Missing complete acoustic draft")
    card = json.loads(targets[2].read_bytes())
    if card["audio"] != cfg["audio"] or card["digests"]["ledger.json"] != files[str(targets[0])]:
        raise ValueError("Mismatched hearing and notation")
    return [path, folder / "seal.json", declaration, *targets], d


def times(entries, out):
    inputs = []
    incoming = []
    for path, folder, seal in entries:
        records, d = issued(path, folder, seal)
        inputs.extend(records)
        incoming.append(d)
    if file_sha256(entries[0][0]) == file_sha256(entries[1][0]):
        raise ValueError("A second copy of the recording supplies no new evidence")
    stamp = begin_run(
        Path.cwd(),
        out,
        inputs=[*inputs, *MODULES, "experiments/conductor/clock.py", "scripts/duet_data.py"],
        outputs=[out / "clocks.json", out / "alignment.npz", out / "decisions.json"],
        settings={"inputs": [r[2] for r in entries], "development": True, "methods": list(METHODS)},
    )
    x, cents_x = spectrum(audio(entries[0][0]))
    y, cents_y = spectrum(audio(entries[1][0]))
    warp = align(x, y)
    original = [
        Clock.from_dict(json.loads((d / "analysis.json").read_bytes())["clock"]) for d in incoming
    ]
    decisions = {"warp": warp.summary(), "cents": [cents_x, cents_y]}
    clocks = {"native": original}
    for method, minimum in [("joint", 1), ("large", 2)]:
        a, b, info = reconcile(warp, *original, minimum_bars=minimum)
        clocks[method] = [a, b]
        decisions[method] = info
    clocks["other"] = (
        original
        if "abstained" in decisions["joint"]
        else [transfer(warp.inverse(), original[1]), transfer(warp, original[0])]
    )
    with (out / "alignment.npz").open("xb") as f:
        np.savez_compressed(f, **vars(warp))
    dump(out / "clocks.json", {k: [c.as_dict() for c in v] for k, v in clocks.items()})
    dump(out / "decisions.json", decisions)
    signature = stamp.seal()
    verify_run(Path.cwd(), out, signature)
    print("Synchronization seal", signature, decisions["warp"], flush=True)
    return signature, incoming


def perform(job):
    dest, method, ledger, time_map, audio_hash = job
    dest.mkdir()
    try:
        score = Score.load(ledger)
        acquired = Clock.from_dict(time_map)
        grid = revalue(acquired, "shorter" if method.endswith("-shorter") else "original")
        written, decisions = write(score.attacks, grid)
        if method == "native" and written != score:
            raise RuntimeError("Single performance control did not reproduce its original ledger")
        dump(
            dest / "analysis.json",
            {"clock": grid.as_dict(), "published": describe(grid), "placement": decisions},
        )
        row = edition(written, dest)
    except (ValueError, ArithmeticError) as exc:
        row = {"failure": str(exc)}
    dump(dest / "attempt.json", row | {"method": method, "audio": audio_hash})
    return dest.parent.parent.name, method, row.get("written", row.get("failure")), row.get("bars")


def run(entries, folder, workers):
    out = folder / "sync"
    signature, paths = times(entries, out)
    maps = json.loads((out / "clocks.json").read_bytes())
    jobs, stamps = [], []
    for i, base in enumerate(paths):
        dest = folder / ("left" if i == 0 else "right")
        ledger = base / "ledger.json"
        audio_hash = file_sha256(entries[i][0])
        methods = {k + suffix: k for k in METHODS for suffix in ("", "-shorter")}
        stamp = begin_run(
            Path.cwd(),
            dest,
            inputs=[
                ledger,
                *MODULES,
                *sources(),
                out / "seal.json",
                out / "clocks.json",
                out / "decisions.json",
            ],
            outputs=[dest / "predictions" / m / "attempt.json" for m in methods],
            output_dirs=[dest / "predictions"],
            settings={
                "audio": audio_hash,
                "readings": methods,
                "primary": "joint",
                "paired": True,
                "synchronization": signature,
                "inputs": [a[2] for a in entries],
            },
        )
        stamps.append((dest, stamp))
        (dest / "predictions").mkdir()
        for name, method in methods.items():
            jobs.append((dest / "predictions" / name, name, ledger, maps[method][i], audio_hash))
    with ProcessPoolExecutor(workers) as pool:
        for report in pool.map(perform, jobs):
            print(*report, flush=True)
    for dest, stamp in stamps:
        sealed = stamp.seal()
        verify_run(Path.cwd(), dest, sealed)
        print(dest, "forecast seal", sealed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--take", action="append", nargs=3, metavar=("AUDIO", "RUN", "SEAL"), required=True
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = p.parse_args()
    if len(args.take) != 2:
        p.error("Supply two complete performances with --take")
    run([(Path(x), Path(y), s) for x, y, s in args.take], args.out, args.workers)
