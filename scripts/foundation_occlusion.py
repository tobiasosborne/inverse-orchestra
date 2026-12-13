"""Diagnostic on 11–12 only. Hide detected bass assignments without editing the WAV."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.foundation import decode, load, observe
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.provenance.history import verify_history
from experiments.sections.views import VIEWS, Views
from orchestra.corpus import SPLIT, reference

from .duet_data import dump
from .duet_metrics import pair
from .foundation_audit import restore
from .foundation_predict import array, copy_octaves
from .sections_audio import bsed

METHODS = ("copy", "detector", "shuffled", "standalone", "full")
MASKS = ("label", "pitch")


def hide(events, fold, mask):
    """Omit every third bass attack. Optionally remove synchronous labels on its pitch."""
    ids = [j for j, a in enumerate(events) if a.part == 11][fold::3]
    hidden = {(events[i].start, events[i].pitch) for i in ids}
    retained = tuple(
        a
        for j, a in enumerate(events)
        if j not in ids and (mask == "label" or (a.start, a.pitch) not in hidden)
    )
    return ids, retained


def infer(job):
    wav, root, folder, model, digest = job
    fitted = load(model, digest)
    key = file_sha256(wav)
    with np.load(root / "predictions" / (key + ".npz")) as stored:
        observed = restore(stored["joint"])
    bank = Views()
    views = [bank.load(view, key) for view in VIEWS]
    result = {}
    for mask in MASKS:
        for i in range(3):
            prefix = f"{mask}_{i}_"
            ids, keep = hide(observed, i, mask)
            result[prefix + "ids"] = np.array(ids, int)
            d = observe(wav, keep, views)
            outputs = {k: decode(d, fitted, k)[0] for k in ("detector", "full", "shuffled")}
            outputs["standalone"] = decode(observe(wav, keep), fitted, "standalone")[0]
            outputs["copy"] = copy_octaves(keep)
            old = set(keep)
            for name, est in outputs.items():
                result[prefix + name] = array(a for a in est if a.part == 11 and a not in old)
    np.savez_compressed(folder / (key + ".npz"), **result)


def score(root, folder, paths):
    result = {mask: {m: [0, 0, 0] for m in METHODS} for mask in MASKS}
    for path in paths:
        key = file_sha256(path)
        # No answer key enters the mask, feature, or prediction stages.
        ref = reference(path)[0]
        with np.load(root / "predictions" / (key + ".npz")) as source:
            i, j = pair(ref, source["joint"]).T
        with np.load(folder / (key + ".npz")) as data:
            for mask in MASKS:
                for k in range(3):
                    prefix = f"{mask}_{k}_"
                    target = ref[i[np.isin(j, data[prefix + "ids"])]]
                    for name in METHODS:
                        proposed = data[prefix + name]
                        entry = result[mask][name]
                        entry[0] += len(pair(target, proposed))
                        entry[1] += len(target)
                        entry[2] += len(proposed)
    return result


def run(root, seal, model, dest, workers):
    verify_history(Path.cwd(), root, seal)
    digest = json.loads((root / "freeze.json").read_text())["settings"]["model"]
    paths = [p for p in bsed() if int(p.name[5:7]) in SPLIT["dev"]]
    inputs = [
        root / "seal.json",
        model,
        Path(__file__),
        Path("scripts/foundation_audit.py"),
        Path("scripts/foundation_predict.py"),
        Path("scripts/duet_metrics.py"),
        *Path("experiments/foundation").glob("*.py"),
    ]
    outputs = []
    bank = Views()
    for path in paths:
        key = file_sha256(path)
        inputs.extend(
            (path, root / "predictions" / (key + ".npz"), *(bank.path(v, key) for v in VIEWS))
        )
        outputs.append(dest / (key + ".npz"))
    lock = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=outputs,
        settings={"status": "development", "model": digest, "first": seal},
    )
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(infer, [(p, root, dest, model, digest) for p in paths]))
    frozen = lock.seal()
    verify_run(Path.cwd(), dest, frozen)
    print("Occlusion seal", frozen, flush=True)
    stats = score(root, dest, paths)
    dump(dest / "scores.json", stats)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    args = p.parse_args()
    run(args.root, args.seal, args.model, args.dest, args.workers)
