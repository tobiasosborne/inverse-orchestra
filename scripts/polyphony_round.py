"""One-way attack inference with all variants declared before opening any answers."""

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch

from experiments.polyphony import detect as public_detect
from experiments.polyphony import events, graph, load, trees
from experiments.polyphony.acoustic import batches
from experiments.polyphony.detect import (
    ACOUSTIC_WEIGHT,
    DUPLICATE,
    FIT,
    THRESHOLD,
    assign,
    checked,
    estimates,
    is_mono,
    join,
)
from experiments.provenance import begin_run, file_sha256
from experiments.sections import detect as legacy
from experiments.sections import trained
from experiments.sections.views import KEYS, VIEWS, Views

RAW = Path("data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz")
ROOT = Path("runs/polyphony")
CONTROL = "38c22fdf8232729b1d0ff833d05ba1975810351ad64086a28487ec2fde4ebb58"
ARMS = (
    "joint",
    "desks",
    "joint_loose",
    "joint_mono",
    "trees",
    "tree_detector",
    "detector",
    "acoustic",
    "unadjusted",
    "no_copies",
    "more_copies",
    "suppress",
    "stereo_only",
    "mono_stereo_only",
    "mono",
    "v2",
)


def paths(split):
    numbers = {"dev": range(11, 13), "test": range(13, 21)}[split]
    result = [p for n in numbers for p in sorted(RAW.glob(f"BSED-{n:02d}_[1234]_*.wav"))]
    if len(result) != 4 * len(numbers):
        raise ValueError(f"Incomplete {split} panel")
    return result


def numeric(attacks):
    return np.array(
        [
            (
                a.start,
                a.end,
                a.pitch,
                a.part,
                a.chair.desk,
                a.velocity,
                a.confidence,
                a.affinity,
                a.source,
            )
            for a in attacks
        ],
        dtype=float,
    ).reshape(-1, 9)


def missing_channels(blocks):
    return [
        {**d, **{name: d[name][:0] for name in KEYS}} if i in (1, 2) else d
        for i, d in enumerate(blocks)
    ]


@lru_cache(maxsize=1)
def models(receipt, old_receipt, stereo_seal, tree_seal):
    torch.set_num_threads(1)
    model = load(receipt)
    weights, old = trained.load(old_receipt)
    verified = json.loads(checked(ROOT / "stereo/seal.json", stereo_seal))["outputs"]
    stereo = []
    for name in ("detector", "acoustic"):
        f = ROOT / "stereo" / (name + ".npz")
        with np.load(BytesIO(checked(f, verified[str(f)])), allow_pickle=False) as z:
            stereo.append(graph.states(dict(z)))
    other = replace(model, detector=stereo[0], acoustic=stereo[1])
    verified = json.loads(checked(ROOT / "trees/seal.json", tree_seal))["outputs"]
    forests = {}
    for name in ("acoustic", "detector"):
        f = ROOT / "trees" / (name + ".joblib")
        forests[name] = joblib.load(BytesIO(checked(f, verified[str(f)])))
    return model, other, weights, old, forests, Views()


def variants(blocks, path, model, other, weights, old, forests):
    env = blocks[0]["env"]
    before = legacy.infer(blocks, weights, old)
    yield "joint", legacy.events(before, env, additional=True)
    yield "desks", legacy.events(before, env, additional=True, duplicate=0.30)
    yield "joint_loose", legacy.events(before, env, threshold=0.20, additional=True, duplicate=0.30)
    single = legacy.infer(missing_channels(blocks), weights, old)
    yield "joint_mono", legacy.events(single, env, additional=True)
    forced = is_mono(blocks, path, None)
    for mono in (True,) if forced else (False, True):
        rows = {
            k: [] for k in ("v2", "stereo_only", "detector", "acoustic", "trees", "tree_detector")
        }
        for o in batches(blocks, model.prior, audio_path=path, mono=mono, bank=model.bank):
            d, a, when = estimates(o, model)
            rows["v2"].append(assign(o, d, a, when, mono))
            alt_d = graph.probabilities(o, other.detector, physical=False)
            alt_a = graph.probabilities(o, other.acoustic, physical=True)
            rows["stereo_only"].append(assign(o, alt_d, alt_a, when, mono))
            if mono != forced:
                continue
            rows["detector"].append(assign(o, d, a, when, mono, weight=0))
            rows["acoustic"].append(assign(o, d, a, when, mono, weight=1))
            for name, forest in forests.items():
                tree = trees.probabilities(o, forest, physical=name == "acoustic")
                q = 0.55 * tree[:, :, 0] + 0.45 * tree[:, :, 1]
                triple = np.stack([q, q * tree[:, :, 2], q], axis=2)
                key = "trees" if name == "acoustic" else "tree_detector"
                rows[key].append(assign(o, triple, triple, when, mono, weight=0))
        choices = {k: join(v, mono) for k, v in rows.items()}
        settings = {"additional": True, "threshold": THRESHOLD, "duplicate": DUPLICATE}
        if mono:
            yield "mono", events(choices["v2"], env, **settings)
            yield "mono_stereo_only", events(choices["stereo_only"], env, **settings)
        if mono == forced:
            for name, c in choices.items():
                yield name, events(c, env, **settings)
            primary = choices["v2"]
            yield "unadjusted", events(primary, env, retime=False, **settings)
            yield "suppress", events(primary, env, repeats=False, **settings)
            yield "no_copies", events(primary, env, **{**settings, "duplicate": None})
            yield "more_copies", events(primary, env, **{**settings, "duplicate": 0.20})


def job(item):
    path, key, folder, receipts = item
    model, other, weights, old, forests, cache = models(*receipts)
    blocks = [cache.load(v, key) for v in VIEWS]
    start = time.perf_counter()
    results = {
        name: numeric(attacks)
        for name, attacks in variants(blocks, path, model, other, weights, old, forests)
    }
    if set(results) != set(ARMS):
        raise ValueError("Incomplete ablation")
    full = time.perf_counter() - start
    # Compare against a separate call to the API actually exposed to score readers.
    start = time.perf_counter()
    check = numeric(public_detect(blocks, model, audio_path=path, additional=True))
    elapsed = time.perf_counter() - start
    if not np.array_equal(check, results["v2"]):
        raise ValueError("Public inference differs from the declared result")
    np.savez_compressed(folder / (key + ".npz"), **results)
    return key, len(check), full, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("receipt")
    parser.add_argument("stereo_seal")
    parser.add_argument("tree_seal")
    parser.add_argument("--control", default=CONTROL)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    root = args.run or ROOT / args.split
    cache = Views()
    receipts = (args.receipt, args.control, args.stereo_seal, args.tree_seal)
    items = [(p, file_sha256(p), root, receipts) for p in paths(args.split)]
    if len({i[1] for i in items}) != len(items):
        raise ValueError("Repeated recordings")
    inputs = [
        *Path("experiments/polyphony").glob("*.py"),
        *Path("scripts").glob("polyphony_*.py"),
        *Path("experiments/sections").glob("*.py"),
        *Path("experiments/provenance").glob("*.py"),
        "experiments/resonance/observe.py",
        "experiments/library/features.py",
        "experiments/library/play.py",
        "orchestra/evidence.py",
        "orchestra/corpus.py",
        "orchestra/grade.py",
        "orchestra/parts.py",
        "orchestra/listen.py",
        "symphony/score.py",
        "scripts/models.sha256",
        trained.RECORD,
        trained.PROFILE / "refit.npz",
        trained.WEIGHTS,
        trained.RECEIPT,
        trained.MODEL,
        *FIT.glob("*"),
        *(ROOT / "stereo").glob("*"),
        *(ROOT / "trees").glob("*"),
    ]
    for p, key, _, _ in items:
        inputs.extend([p, *(cache.path(v, key) for v in VIEWS)])
    freeze = begin_run(
        Path.cwd(),
        root,
        inputs=inputs,
        outputs=[root / (key + ".npz") for p, key, _, _ in items],
        settings={
            "split": args.split,
            "arms": ARMS,
            "primary": "v2",
            "receipts": receipts,
            "threshold": THRESHOLD,
            "duplicate": DUPLICATE,
            "acoustic_weight": ACOUSTIC_WEIGHT,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "torch": str(torch.__version__),
        },
    )
    print("freeze", freeze.freeze_digest, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for index, (key, count, full, api) in enumerate(pool.map(job, items), 1):
            print("record", index, key, count, round(full, 3), round(api, 3), flush=True)
    print("seal", freeze.seal(), flush=True)


if __name__ == "__main__":
    main()
