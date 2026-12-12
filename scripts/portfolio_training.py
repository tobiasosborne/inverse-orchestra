"""Build paired local exercises using only the pinned Iowa training scales."""

import argparse
import json
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.library.analysis import RATE as ORIGINAL
from experiments.library.analysis import condition, scales
from experiments.library.material import MANIFEST, ROOT, iowa_path, sources
from experiments.library.play import Library
from experiments.portfolio.exercises import RATE, exercise, perform
from experiments.provenance import begin_run, file_sha256, verify_run
from orchestra.parts import PARTS

SOURCE = ROOT / "bank.npz"
DEST = Path("runs/portfolio/training")
_FRAGMENTS = {}
_BANK = None


def rows_for(name):
    return ROOT / "prediction" / (name.lower().replace(" ", "_") + ".json")


def load_tones():
    """Use only the original training scale boundaries, without external test samples."""
    for row in sources("train"):
        name = row["name"]
        cuts = defaultdict(list)
        for tone in json.loads(rows_for(name).read_text()):
            if "row" in tone:
                cuts[tone["file"]].append(tone)
        for key, audio in scales(iowa_path(row)):
            x = condition(audio, key)
            for tone in cuts[key]:
                a, b = (round(tone[k] * ORIGINAL) for k in ("start_s", "end_s"))
                _FRAGMENTS.setdefault(name, []).append((tone["measured_midi"], x[a:b].copy()))


def sample(event, seed):
    """Warp a neighboring recorded tone in time and pitch and taper its release."""
    notes = _FRAGMENTS[PARTS[event.part].name]
    rng = np.random.default_rng(seed)
    distance = abs(np.array([p for p, _ in notes]) - event.pitch)
    near = np.flatnonzero(distance <= distance.min() + 1.25)
    pitch, raw = notes[rng.choice(near)]
    ratio = (ORIGINAL / RATE) * 2 ** ((event.pitch + event.cents / 100 - pitch) / 12)
    total = round((event.end - event.onset + rng.uniform(0.020, 0.11)) * RATE)
    grid = ratio * np.arange(min(total, int(len(raw) / ratio)))
    x = np.interp(grid, np.arange(len(raw)), raw)
    rise = min(round(0.008 * RATE), len(x) // 4)
    fall = min(round(0.060 * RATE), len(x) // 3)
    x[:rise] *= np.linspace(0, 1, rise) ** 2
    x[-fall:] *= np.linspace(1, 0, fall) ** 2
    return x.astype(np.float32)


def write(job):
    idx, path = job
    events = exercise(idx)
    notes = np.array([(e.onset, e.end, e.pitch, e.part, e.seat) for e in events])
    recorded = perform(idx, events, _BANK, sample)
    synthetic = perform(idx, events, _BANK)
    if not all(np.isfinite(a).all() for a in (recorded, synthetic)):
        raise ValueError("Invalid training audio")
    with path.open("xb") as f:
        np.savez(f, recorded=recorded, synthetic=synthetic, notes=notes)
    return len(notes)


def run(dest, count, workers):
    global _BANK
    inputs = [
        SOURCE,
        MANIFEST,
        ROOT / "freeze.json",
        Path(__file__),
        Path("experiments/portfolio/exercises.py"),
        Path("orchestra/parts.py"),
        *sorted(Path("experiments/library").glob("*.py")),
    ]
    receipt = json.loads((ROOT / "freeze.json").read_text())
    for item in sources("train"):
        notes = rows_for(item["name"])
        inputs.extend((iowa_path(item), notes))
        if file_sha256(notes) != receipt["files"][str(notes.relative_to(ROOT))]:
            raise ValueError("Different source boundaries")
    if file_sha256(SOURCE) != receipt["files"][SOURCE.name]:
        raise ValueError("Different training library")
    paths = [dest / f"{i:04d}.npz" for i in range(count)]
    record = begin_run(
        Path.cwd(), dest, inputs=inputs, outputs=paths, settings={"clips": count, "rate": RATE}
    )
    start = time.monotonic()
    load_tones()
    print(sum(map(len, _FRAGMENTS.values())), "observations", flush=True)
    _BANK = Library(SOURCE, sample_rate=RATE)
    # This separate CPU command never initializes CUDA or a thread pool.
    with mp.get_context("fork").Pool(workers) as pool:
        n = 0
        for i, k in enumerate(pool.imap(write, enumerate(paths)), 1):
            n += k
            if i % 6 == 0:
                print(i, n, round(time.monotonic() - start, 1), flush=True)
    seal = record.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Paired notes", n, "seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--clips", type=int, default=96)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    args = p.parse_args()
    run(args.out, args.clips, args.workers)
