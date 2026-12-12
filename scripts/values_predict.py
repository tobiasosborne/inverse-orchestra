"""Issue and seal revised editions from anonymous, already sealed acoustic ledgers."""

import argparse
import json
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.values import _write, revise
from experiments.values.choices import options
from experiments.values.pulse import subdivision
from orchestra.pulse import Q
from symphony.quantize import endings, locate, quantized_clock
from symphony.score import PPQ, Attack, Bar, Chair, Score
from symphony.transcribe import ARMS, edition

from .duet_data import dump
from .symphony_round import verify

FIRST = Path("outputs/symphony/beethoven-first")
SEALS = Path("benchmarks/symphony-first-seals.json")
QUARTETS = Path("outputs/clock/round-1")
LINKED = "5e46e1c60678bcee3278edd18c1870819c15eb22d871d8127b2633d411340702"
METHODS = {
    "joint": ("release", "next", "fixed", "without_peers", "duration", "full"),
    "single": ("full",),
    "desks": ("full",),
    "quartet": ("base", "fixed", "duration", "full"),
}


def inputs(quartet):
    if not quartet:
        seal = json.loads(SEALS.read_text())["batches"]["beethoven-first"]["seal"]
        keys = verify(FIRST, seal, archived=True)
        return [
            (arm, key, FIRST / "predictions" / key / arm / "ledger.json")
            for arm in ARMS
            for key in keys
        ]
    seal = QUARTETS / "seal.json"
    if file_sha256(seal) != LINKED:
        raise ValueError("Changed quartet round")
    items = []
    for path, digest in json.loads(seal.read_text())["files"].items():
        if path.endswith("/linked/run.json"):
            source = QUARTETS / path
            if file_sha256(source) != digest:
                raise ValueError("Changed quartet attacks")
            items.append(("quartet", source.parent.parent.name, source))
    if len(items) != 79:
        raise ValueError("Expected 79 distinct recordings")
    return items


def quartet_score(source):
    """Reuse the quartet specialist's assignments and pulse, not its note values."""
    data = json.loads(source.read_text())
    chairs = {"Violin I": Chair(8), "Violin II": Chair(8, 2), "Viola": Chair(9), "Cello": Chair(10)}
    events = tuple(Attack(t, u, p, chairs[name], 75, 1, 1) for name, _, _, p, t, u in data["notes"])
    edges = np.asarray(data["bars"]) / Q
    clock = Clock(
        np.asarray(data["times"]),
        np.linspace(0, edges[-1], len(data["times"])),
        edges,
        tuple(map(tuple, data["meters"])),
    )
    ticks, timing = quantized_clock(clock)
    starts, slots = locate(events, clock, ticks)
    bars = tuple(
        Bar(int(a), int(b), *m, data["key"], data["mode"])
        for a, b, m in zip(ticks[:-1], ticks[1:], clock.meters, strict=True)
    )
    notes = tuple(sorted(endings(events, starts, slots, clock), key=lambda n: (n.start, n.attack)))
    return Score(bars, timing, events, notes)


def candidates(score, method, models):
    if method == "base":
        return score
    if method in ("release", "next"):
        starts, unit = subdivision(score, False)
        bank = options(score, starts, unit)
        # In a tie use the shorter candidate. If there is no successor
        # on this desk, keep the same nearest-release rule in both arms.
        choice = -bank.error
        if method == "next":
            choice = choice + (1 + bank.error.max()) * bank.features[:, bank.names.index("next")]
        return _write(score, starts, bank.choose(choice))
    if method == "fixed":
        return revise(score)
    if method == "without_peers":
        return revise(score, models[method])
    return revise(score, models["full"], move=method != "duration")


def predict(job):
    arm, key, source, folder, models = job
    base = quartet_score(source) if arm == "quartet" else Score.load(source)
    for method in METHODS[arm]:
        dest = folder / arm / key / method
        score = candidates(base, method, models)
        dump(dest / "attempt.json", edition(score, dest))
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(out, model, quartet, workers):
    start = time.monotonic()
    jobs = inputs(quartet)
    root = out / "predictions"
    paths = [
        root / arm / key / method / "attempt.json"
        for arm, key, _ in jobs
        for method in METHODS[arm]
    ]
    code = [
        Path(__file__),
        Path("benchmarks/values.md"),
        Path("scripts/symphony_round.py"),
        Path("scripts/duet_data.py"),
        Path("orchestra/parts.py"),
        Path("orchestra/pulse.py"),
        Path("experiments/conductor/clock.py"),
        Path("experiments/provenance/__init__.py"),
        *Path("experiments/values").glob("*.py"),
        *(Path("symphony") / f"{s}.py" for s in ("score", "quantize", "transcribe")),
        *(
            p
            for p in Path("symphony/engraving").glob("*.py")
            if p.stem not in ("lily", "clefs", "publish")
        ),
    ]
    spec = begin_run(
        Path.cwd(),
        out,
        inputs=[*code, model, *(p for _, _, p in jobs)],
        outputs=[*paths, out / "resource.json"],
        output_dirs=[root],
        settings={
            "quartet": quartet,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "methods": METHODS,
            "primary": "full",
            "ticks": PPQ,
        },
    )
    print("Freeze", spec.freeze_digest, flush=True)
    models = json.loads(model.read_text())
    with ProcessPoolExecutor(workers) as pool:
        peaks = list(pool.map(predict, [(*job, root, models) for job in jobs]))
    dump(
        out / "resource.json",
        {
            "workers": workers,
            "seconds": time.monotonic() - start,
            "editions": len(paths),
            "peak_worker_kib": max(peaks),
        },
    )
    seal = spec.seal()
    verify_run(Path.cwd(), out, seal)
    print("Seal", seal, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--quartet", action="store_true")
    p.add_argument("--workers", type=int, default=6, choices=range(1, 11))
    args = p.parse_args()
    run(args.out, args.model, args.quartet, args.workers)
