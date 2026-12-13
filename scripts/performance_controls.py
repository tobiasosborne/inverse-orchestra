"""Audit the cross-performance gate on distinct Beethoven renditions and impostors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.performances.warp import align, audio, spectrum
from experiments.provenance import begin_run, file_sha256, verify_run

from .duet_data import dump
from .sections_audio import bsed


def one(item):
    left, right, matched = item
    x, _ = spectrum(audio(left))
    y, _ = spectrum(audio(right))
    response = {"left": file_sha256(left), "right": file_sha256(right), "matched_work": matched}
    try:
        w = align(x, y)
    except ValueError as exc:
        return response | {"accept": False, "error": str(exc)}
    report = w.summary()
    return (
        response | report | {"accept": report["gain"] >= 0.14 and report["mean_similarity"] >= 0.55}
    )


def assignments(paths):
    """Two genuine takes or two different movements of about the same duration."""
    import soundfile as sf

    groups = [paths[k : k + 4] for k in range(0, len(paths), 4)]
    if not groups or any(len(m) != 4 for m in groups):
        raise ValueError("Expected complete quartets of recordings")
    length = {p: sf.info(p).duration for p in paths}
    used = set()
    for i, group in enumerate(groups):
        for x, y in combinations(group, 2):
            yield x, y, True
            # Keep the query fixed. Use the closest unused duration in a
            # different excerpt, with no files designated by the classifier.
            options = [
                p
                for j, g in enumerate(groups)
                if j != i
                for p in g
                if frozenset((p, x)) not in used
            ]
            best = min(options, key=lambda p: abs(length[p] - length[y]))
            used.add(frozenset((best, x)))
            yield x, best, False


def run(out, workers):
    paths = bsed()
    jobs = list(assignments(paths))
    target = out / "gate.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            "scripts/duet_data.py",
            "scripts/sections_audio.py",
            "experiments/performances/warp.py",
            "experiments/performances/counts.py",
            *paths,
        ],
        outputs=[target],
        settings={"similarity": 0.55, "gain": 0.14, "development": True, "pairs": len(jobs)},
    )
    with ProcessPoolExecutor(workers) as pool:
        trials = list(pool.map(one, jobs, chunksize=2))
    dump(target, trials)
    digest = frozen.seal()
    verify_run(Path.cwd(), out, digest)
    for matched in (True, False):
        subset = [r for r in trials if r["matched_work"] == matched]
        scores = [r["gain"] for r in subset if "gain" in r]
        print(
            "Matched" if matched else "Different",
            sum(r["accept"] for r in subset),
            len(subset),
            "gain percentiles",
            np.percentile(scores, [5, 50, 95]),
            "no path",
            len(subset) - len(scores),
        )
    print("Gate seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    a = p.parse_args()
    run(a.out, a.workers)
