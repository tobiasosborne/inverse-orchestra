"""Train the first-stage model with distinct onset labels and passage-held-out priors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.polyphony.match import targets
from experiments.provenance import begin_run, file_sha256
from experiments.sections.views import PRIMARY, VIEWS, Views
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.evidence import features
from orchestra.train import fit

ROOT = Path("runs/polyphony")
PRIORS = ROOT / "priors"
MIXES = Path("data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz")
SPLITS = {"train": range(1, 11), "dev": range(11, 13), "test": range(13, 21)}


@lru_cache(maxsize=1)
def cache():
    return Views()


def panel(split):
    paths = [p for n in SPLITS[split] for p in sorted(MIXES.glob(f"BSED-{n:02d}_[1234]_*.wav"))]
    if len(paths) != 4 * len(SPLITS[split]):
        raise ValueError(f"Incomplete {split} set")
    return paths


def acoustic(path):
    key = file_sha256(path)
    return [cache().path(v, key) for v in VIEWS]


def grouped(job):
    fold, output = job
    examples = []
    for i, wav in enumerate(panel("train")):
        if i // 8 == fold:
            continue
        d = cache().load(PRIMARY, file_sha256(wav))
        y = targets(d["meta"], reference(wav)[0])
        examples.append((features(d)[0], y))
    state = fit(examples)
    np.savez_compressed(output, **state)
    return file_sha256(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    args = parser.parse_args()
    files = [
        Path(__file__),
        "experiments/polyphony/match.py",
        "experiments/sections/views.py",
        "orchestra/train.py",
        "orchestra/corpus.py",
        "orchestra/evidence.py",
        "orchestra/parts.py",
    ]
    for wav in panel("train"):
        files.extend([wav, acoustic(wav)[0], ANNOTATIONS / (wav.stem + ".csv")])
    jobs = [(i, PRIORS / f"fold-{i}.npz") for i in range(5)] + [(-1, PRIORS / "full.npz")]
    frozen = begin_run(
        Path.cwd(),
        PRIORS,
        inputs=files,
        outputs=[f for _, f in jobs],
        settings={"held": "two adjoining passages including all takes", "workers": args.workers},
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for i, k in enumerate(pool.map(grouped, jobs)):
            print(i, k, flush=True)
    print("seal", frozen.seal())


if __name__ == "__main__":
    main()
