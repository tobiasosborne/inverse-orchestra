"""Cache label-free observations for grouped training and tuning. Leave test audio for inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.polyphony.acoustic import BANK, Observations, batches, near_mono
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.views import VIEWS
from scripts.polyphony_priors import PRIORS, ROOT, acoustic, cache, panel

OBS = ROOT / "observations"


def code():
    return [
        Path(p)
        for p in (
            "experiments/polyphony/acoustic.py",
            "experiments/polyphony/pool.py",
            "experiments/polyphony/match.py",
            "experiments/sections/context.py",
            "experiments/sections/pool.py",
            "experiments/sections/views.py",
            "experiments/library/features.py",
            "experiments/library/play.py",
            "experiments/resonance/observe.py",
            "experiments/provenance/cache.py",
            "experiments/provenance/__init__.py",
            "orchestra/evidence.py",
            "orchestra/parts.py",
            "scripts/polyphony_priors.py",
            "scripts/polyphony_prepare.py",
        )
    ]


def variants(path):
    key = file_sha256(path)
    return (OBS / (key + ".npz"), OBS / (key + "-mono.npz"))


def compute(item):
    path, prior = item
    weights = dict(np.load(prior))
    digest = file_sha256(path)
    views = [cache().load(v, digest) for v in VIEWS]
    native = near_mono(path)
    count = []
    for mono, output in zip((False, True), variants(path), strict=True):
        rows = list(batches(views, weights, audio_path=path, mono=mono))
        data = {
            k: np.concatenate([getattr(piece, k) for piece in rows])
            for k in Observations.__annotations__
        }
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("Invalid observations")
        np.savez_compressed(output, **data, native=native)
        count.append(len(data["meta"]))
    return path.name, native, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_seal")
    parser.add_argument("--workers", type=int, choices=range(1, 10), default=6)
    args = parser.parse_args()
    verify_run(Path.cwd(), PRIORS, args.prior_seal)
    jobs = [(p, PRIORS / f"fold-{i // 8}.npz") for i, p in enumerate(panel("train"))]
    jobs.extend((p, PRIORS / "full.npz") for p in panel("dev"))
    files = [*code(), BANK, PRIORS / "seal.json"]
    outputs = []
    for wav, prior in jobs:
        files.extend([wav, prior, *acoustic(wav)])
        outputs.extend(variants(wav))
    run = begin_run(
        Path.cwd(),
        OBS,
        inputs=files,
        outputs=outputs,
        settings={"prior": args.prior_seal, "mono": "mix and two pitch shifts"},
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(compute, jobs)):
            print(i, result, flush=True)
    print("seal", run.seal(), flush=True)


if __name__ == "__main__":
    main()
