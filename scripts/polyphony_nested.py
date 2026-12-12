"""Cross-fit the two detector stages inside the training set for threshold diagnostics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.polyphony import graph
from experiments.polyphony.acoustic import BANK, Observations, batches
from experiments.polyphony.match import labels, targets
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.views import PRIMARY, VIEWS
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.evidence import features
from orchestra.train import fit
from scripts import polyphony_graph as trainer
from scripts.polyphony_prepare import OBS, code, variants
from scripts.polyphony_priors import ROOT, acoustic, cache, panel

NEST = ROOT / "nested"
PAIRS = tuple(combinations(range(5), 2))


def inner_path(outer, wav, mono):
    return NEST / "observations" / f"{outer}-{wav.stem}-{int(mono)}.npz"


def prior(pair):
    samples = []
    for i, wav in enumerate(panel("train")):
        if i // 8 in pair:
            continue
        d = cache().load(PRIMARY, file_sha256(wav))
        y = targets(d["meta"], reference(wav)[0])
        samples.append((features(d)[0], y))
    params = fit(samples)
    for i, wav in enumerate(panel("train")):
        if i // 8 not in pair:
            continue
        outer = pair[1] if i // 8 == pair[0] else pair[0]
        key = file_sha256(wav)
        views = [cache().load(v, key) for v in VIEWS]
        for mono in (False, True):
            rows = list(batches(views, params, audio_path=wav, mono=mono))
            arrays = {
                k: np.concatenate([getattr(piece, k) for piece in rows])
                for k in Observations.__annotations__
            }
            np.savez_compressed(inner_path(outer, wav, mono), **arrays)
    return pair


def independent(fold):
    torch.set_num_threads(1)
    held = []
    examples = []
    for i, wav in enumerate(panel("train")):
        if i // 8 == fold:
            held.append(wav)
            continue
        ref, rows = reference(wav)
        for mono in (False, True):
            o = Observations.load(inner_path(fold, wav, mono))
            votes = labels(o.meta, ref, strength=o.support, desks=[row["part"] for row in rows])
            examples.append((o, torch.tensor(votes, dtype=torch.float32)))
    results = {}
    for physical in (True, False):
        data = [(graph.encode(o, physical), v) for o, v in examples]
        stats = graph.normalize([x for x, _ in data])
        trainer.INPUTS = {physical: (stats, [(graph.tensors(x, stats), y) for x, y in data])}
        states = [trainer.fit((physical, seed)) for seed in trainer.SEEDS[:2]]
        model = graph.states({**stats, **{k: np.stack([r[k] for r in states]) for k in states[0]}})
        name = "acoustic" if physical else "detector"
        for wav in held:
            for path in variants(wav):
                prediction = graph.probabilities(Observations.load(path), model, physical=physical)
                results.setdefault(path.name, {})[name] = prediction
    for name, d in results.items():
        np.savez_compressed(NEST / "scores" / name, **d)
    return fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation_seal")
    args = parser.parse_args()
    verify_run(Path.cwd(), OBS, args.observation_seal)
    torch.set_num_threads(1)
    files = [
        *code(),
        Path(__file__),
        BANK,
        OBS / "seal.json",
        "scripts/polyphony_graph.py",
        "experiments/polyphony/graph.py",
        "experiments/polyphony/trees.py",
        "orchestra/train.py",
    ]
    outputs = []
    for p in panel("train"):
        files.extend([ANNOTATIONS / (p.stem + ".csv"), *variants(p), p, *acoustic(p)])
        outputs.extend([NEST / "scores" / v.name for v in variants(p)])
    run = begin_run(
        Path.cwd(),
        NEST,
        inputs=files,
        outputs=outputs,
        settings={
            "observations": args.observation_seal,
            "seeds": trainer.SEEDS[:2],
            "outer": 5,
            "inner": 4,
        },
    )
    (NEST / "observations").mkdir()
    (NEST / "scores").mkdir()
    with ProcessPoolExecutor(4) as pool:
        for pair in pool.map(prior, PAIRS):
            print("inner", pair, flush=True)
    with ProcessPoolExecutor(5) as pool:
        for k in pool.map(independent, range(5)):
            print("outer", k, flush=True)
    print("seal", run.seal(), flush=True)


if __name__ == "__main__":
    main()
