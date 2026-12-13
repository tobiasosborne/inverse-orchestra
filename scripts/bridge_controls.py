"""Measure cross-recording alignment on the exposed Beethoven panel.

The matching path sees sound only. Identity and expected match status are
attached afterwards. Preserve the paths for independent note experiments.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.bridge.sync import synchronize, transpose
from experiments.performances.warp import FPS, audio, spectrum
from experiments.provenance import begin_run, file_sha256, verify_run

from .duet_data import dump
from .performance_controls import assignments
from .sections_audio import bsed


@lru_cache(maxsize=24)
def features(wav):
    return spectrum(audio(wav))[0]


def trial(job):
    left, right, perturbation = job
    try:
        x, y = features(left), features(right)
        if perturbation == "raise":
            y = transpose(y, 1)
        elif perturbation == "cut":
            start = len(y) // 2
            length = min(len(y) // 4, FPS * 4)
            y = np.concatenate((y[:start], y[start + length :]))
        match, report = synchronize(x, y)
        if perturbation == "cut":
            # The coordinates of the removed passage are known on the source
            # track. A confident match anywhere inside this interval is false.
            inside = np.arange(start, start + length) / FPS
            report["cut_voted"] = float(np.mean(match.coordinates(inside)[1] > 0))
        data = np.column_stack((match.left, match.right, match.trust))
    except (ValueError, RuntimeError) as exc:
        data = np.empty((0, 3))
        report = {"accepted": False, "error": str(exc)}
    return report, data


def run(out, workers):
    paths = bsed()
    keys = {p: file_sha256(p) for p in paths}
    if len(set(keys.values())) != len(paths):
        raise ValueError("Duplicate recordings")
    plan = [(a, b, "matched" if same else "wrong") for a, b, same in assignments(paths)]
    plan.extend((a, b, "raise") for a, b in zip(paths[::4], paths[1::4], strict=True))
    plan.extend((a, a, "cut") for a in paths[::4])
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            "scripts/performance_controls.py",
            "scripts/sections_audio.py",
            "scripts/duet_data.py",
            "experiments/bridge/sync.py",
            "experiments/performances/warp.py",
            *paths,
        ],
        outputs=[out / "gate.json", out / "paths.npz"],
        settings={"stage": "development", "trials": len(plan), "coverage": "fraction of knots"},
    )
    rows, routes = [], {}
    with ProcessPoolExecutor(workers) as pool:
        for i, ((a, b, kind), (report, data)) in enumerate(
            zip(plan, pool.map(trial, plan, chunksize=4), strict=True)
        ):
            rows.append(dict(left=keys[a], right=keys[b], kind=kind, index=i, **report))
            routes[str(i)] = data
    dump(out / "gate.json", rows)
    with (out / "paths.npz").open("xb") as f:
        np.savez_compressed(f, **routes)
    digest = frozen.seal()
    verify_run(Path.cwd(), out, digest)
    for kind in ("matched", "wrong", "raise", "cut"):
        subset = [r for r in rows if r["kind"] == kind]
        print(
            kind,
            sum(r["accepted"] for r in subset),
            "/",
            len(subset),
            "no path",
            sum("error" in r for r in subset),
        )
        for name in ("covered_knot_fraction", "cut_voted", "transpose_right"):
            values = [r[name] for r in subset if name in r]
            if values:
                print(name, np.percentile(values, [5, 50, 95]), "mean", np.mean(values))
    print("Gate seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = p.parse_args()
    run(args.out, args.workers)
