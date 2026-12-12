"""Independent grading of frozen arrays. No model fits or acoustic template queries."""

import argparse
import csv
import hashlib
import json
import resource
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.library.analysis import analyze, cuts, read
from experiments.library.features import INSTRUMENTS, STRINGS
from experiments.library.material import (
    ROOT,
    digest,
    iowa_path,
    measure_iowa,
    sources,
    tinysol,
    write,
)

ALIASES = {
    "Bass Tuba": "Tuba",
    "French Horn": "Horn",
    "Trumpet in C": "Trumpet",
    "Contrabass": "Double bass",
    "Violoncello": "Cello",
    "Clarinet in B-flat": "Clarinet",
    "Clarinet in Bb": "Clarinet",
    "Clarinet in B Flat": "Clarinet",
    "Double Bass": "Double bass",
    "Cello": "Cello",
    "Tenor Trombone": "Trombone",
}


def verify(root):
    receipt = json.loads((root / "freeze.json").read_text())
    for name, sha in receipt["files"].items():
        if digest(root / name) != sha:
            raise ValueError(f"Frozen file changed: {name}")
    signature = hashlib.sha256("".join(receipt["files"].values()).encode()).hexdigest()
    if signature != receipt["sha256"]:
        raise ValueError("Frozen signature mismatch")
    changed = [p for p, sha in receipt["code"].items() if digest(Path(p)) != sha]
    if changed:
        raise ValueError(f"Grading requires the frozen sources: {changed}")
    return receipt


def unit(x):
    return x / np.maximum(1e-12, np.sqrt(np.sum(x * x, axis=-1, keepdims=True)))


def errors(pitch, observed, predicted):
    """Output axes are model, note and metric. Phases have separate metrics."""
    valid = (440 * 2 ** ((pitch[:, None] - 69) / 12) * np.arange(1, 33)) < 10600
    if not valid.any(axis=1).all():
        raise ValueError("No harmonics below cutoff")
    target = unit(observed[..., :32].astype(float) * valid[:, None, :])
    estimate = unit(predicted[..., :32].astype(float) * valid[:, None, :])
    if not (np.isfinite(estimate).all() and np.isfinite(target).all()):
        raise ValueError("Nonfinite spectrum")
    delta = abs(20 * np.log10(np.maximum(estimate, 0.001) / np.maximum(target, 0.001)))
    log_error = delta.sum(axis=-1) / valid.sum(axis=-1)[:, None]
    linear = np.square(estimate - target).sum(axis=-1)
    return np.concatenate([log_error, linear], axis=-1)


def summarize(by_instrument, variants):
    """Average notes in a voice, then give every represented voice equal weight."""
    data = {}
    for i, variant in enumerate(variants):
        rows = {}
        for name, metrics in by_instrument.items():
            n = metrics.shape[1]
            if n:
                keys = ("attack_db", "sustain_db", "attack_squared", "sustain_squared", "accuracy")
                rows[name] = {k: float(v) for k, v in zip(keys, metrics[i].mean(axis=0))}
                rows[name]["n"] = n
        if not rows:
            continue
        macro = {
            k: float(np.mean([r[k] for r in rows.values()])) for k in next(iter(rows.values()))
        }
        macro["n"] = sum(row["n"] for row in rows.values())
        data[variant] = {"instruments": rows, "macro": macro}
    return data


def cross_validation(root, variants):
    grouped = {}
    grid = []
    for name in INSTRUMENTS:
        stem = name.lower().replace(" ", "_")
        with np.load(root / "prediction" / (stem + ".npz")) as truth:
            p, d, obs = truth["pitch"], truth["dynamic"], truth["shape"]
        with np.load(root / "prediction" / (stem + "_predictions.npz")) as predictions:
            grid.append(predictions["transfer"])
            splits = {f"class_{i:02}": p % 12 == i for i in range(12)}
            splits.update(
                low=p <= p.min() + 5, high=p >= p.max() - 5, pp=d == -1, mf=d == 0, ff=d == 1
            )
            for key, mask in splits.items():
                if not np.array_equal(np.flatnonzero(mask), predictions[key + "_rows"]):
                    raise ValueError(f"Wrong membership for {name} {key}")
                values = errors(p[mask], obs[mask], predictions[key])
                grouped.setdefault(key, {})[name] = values
        grouped.setdefault("pitch_classes", {})[name] = np.concatenate(
            [grouped[f"class_{i:02}"][name] for i in range(12)], axis=1
        )
    return {k: summarize(v, variants) for k, v in grouped.items()}, np.stack(grid)


def transfer_iowa(grid, variants):
    grouped = {}
    for name in STRINGS:
        records = [
            measure_iowa(iowa_path(row)) for row in sources("transfer") if row["name"] == name
        ]
        pitch = np.concatenate([r.pitch for r, _ in records])
        observed = np.concatenate([r.shape for r, _ in records])
        estimates = grid[INSTRUMENTS.index(name)][:, pitch, 2]
        grouped[name] = errors(pitch, observed, estimates)
    return summarize(grouped, variants)


def natural_files(root):
    """Keep the supplied fold, pitch and dynamic IDs. No manual target exclusions."""
    names = {}
    with (root / "TinySOL_metadata.csv").open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            name = ALIASES.get(row[4], row[4])
            if name in ("Accordion", "Alto Saxophone") or not row[0].endswith("-N.wav"):
                continue
            names[row[0]] = (INSTRUMENTS.index(name), int(row[1]), int(row[8]), int(row[10]))
    if {x[0] for x in names.values()} != set(range(len(INSTRUMENTS))):
        raise ValueError("Incomplete TinySOL instrument coverage")
    with tarfile.open(root / "TinySOL.tar.gz", "r|gz") as archive:
        for member in archive:
            path = member.name.removeprefix("./")
            if path in names:
                yield names.pop(path), archive.extractfile(member).read()
    if names:
        raise ValueError(f"Missing {len(names)} TinySOL tracks")


def measure_single(item):
    record, raw = item
    x = read(raw)
    spans = cuts(x)
    a, b = max(spans, key=lambda span: span[1] - span[0], default=(0, len(x)))
    return record, analyze(x[a:b], record[2]).shape


def classify(grid, pitch, observed):
    # No dynamic, instrument, training range or provenance supplied by the target.
    distance = []
    for candidate in grid:
        scores = errors(pitch, observed, candidate[:, pitch, 2])
        distance.append(scores[..., 3])
    return np.argmin(distance, axis=0)


def transfer_tinysol(grid, variants, workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(measure_single, natural_files(tinysol()), chunksize=8))
    labels, obs = zip(*rows, strict=True)
    truth, folds, pitch, dynamic = np.array(labels).T
    obs = np.array(obs)
    predicted = classify(grid, pitch, obs)
    confusion = {}
    for arm, answer in zip(variants, predicted, strict=True):
        counts = np.zeros((len(INSTRUMENTS), len(INSTRUMENTS)), int)
        np.add.at(counts, (truth, answer), 1)
        confusion[arm] = counts.tolist()
    conditions = {"all": np.ones(len(rows), dtype=bool)}
    conditions.update({f"fold_{k}": folds == k for k in range(5)})
    table = {}
    for key, mask in conditions.items():
        by_name = {}
        for idx, name in enumerate(INSTRUMENTS):
            use = mask & (truth == idx)
            estimate = grid[idx][:, pitch[use], dynamic[use]]
            scores = errors(pitch[use], obs[use], estimate)
            correct = predicted[:, use] == idx
            by_name[name] = np.concatenate([scores, correct[..., None]], axis=2)
        table[key] = summarize(by_name, variants)
    return {"conditions": table, "order": INSTRUMENTS, "confusion": confusion}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 11))
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs/library/grade.json"))
    args = parser.parse_args()
    start = time.perf_counter()
    if args.output.exists():
        parser.error("Use a new --output path to preserve original grades.")
    receipt = verify(args.run)
    variants = receipt["variants"]
    cv, grid = cross_validation(args.run, variants)
    iowa = transfer_iowa(grid, variants)
    tiny = transfer_tinysol(grid, variants, args.workers)
    report = {
        "sha256": receipt["sha256"],
        "cv": cv,
        "iowa": iowa,
        "tinysol": tiny,
        "grade_seconds": time.perf_counter() - start,
        "largest_child_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    write(args.output, report)
    for name, scores in [
        ("pitch_classes", cv["pitch_classes"]),
        ("iowa", iowa),
        ("tinysol", tiny["conditions"]["all"]),
    ]:
        for key in variants:
            print(name, key, scores[key]["macro"], flush=True)


if __name__ == "__main__":
    main()
