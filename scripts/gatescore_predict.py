"""Issue fixed-onset editions using only ledgers, observations and frozen coefficients."""

import argparse
import json
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.gatescore import RULES, choose, load
from experiments.gatescore.values import options
from experiments.provenance import _read_record, begin_run, file_sha256, verify_run
from experiments.values import _write
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump
from .gatescore_observe import entries

COMMON = ("original", "nearest", "next", "rules", "prior", "real", "single_pass", "full")
REAL = (*COMMON, "without_wave", "shuffled")


def signed(root, digest):
    """Read output hashes without opening any fitting inputs or answer keys."""
    record = _read_record(root / "seal.json", digest)
    freeze = _read_record(root / "freeze.json", record["freeze"])
    name = root.resolve().relative_to(Path.cwd()).as_posix()
    if record["run"] != name or freeze["run"] != name:
        raise ValueError("Mismatched experiment directory")
    return {Path(p): v for p, v in record["outputs"].items()}


def checked(outputs, path):
    key = path.resolve().relative_to(Path.cwd())
    if file_sha256(path) != outputs[key]:
        raise ValueError("Changed sealed input")
    return path


def shuffle(curves, contact):
    """Move whole profiles together among similarly long attacks within one WAV."""
    rng = np.random.default_rng(1284)
    perm = np.arange(len(contact))
    bands = np.searchsorted(np.quantile(contact, [0.2, 0.4, 0.6, 0.8]), contact)
    for k in np.unique(bands):
        indices = np.flatnonzero(bands == k)
        perm[indices] = rng.permutation(indices)
    return curves[perm]


def readings(score, model, curves):
    bank = options(score)
    yield "original", score

    def write(ticks):
        return _write(score, bank.start, ticks)

    duration = score.time(bank.start[bank.index] + bank.length) - score.time(bank.start)[bank.index]
    yield "nearest", write(bank.choose(-abs(duration - bank.contact[bank.index])))
    yield "next", write(bank.choose(bank.features["next"] + 0.01 * bank.features["original"]))

    def issue(weights, wave=None, *, vote=True):
        return write(choose(score, bank, weights, wave, vote=vote))

    yield "rules", issue(RULES)
    yield "prior", issue(model["prior"])
    if curves is not None:
        yield "without_wave", issue(model["contact"])
        yield "shuffled", issue(model["wave"], shuffle(curves, bank.contact))
    main = model["contact" if curves is None else "wave"]
    yield "real", issue(model["real" if curves is None else "real_wave"], curves)
    yield "single_pass", issue(main, curves, vote=False)
    yield "full", issue(main, curves)


def fixed(source, score):
    def starts(s):
        return sorted((n.attack, n.start) for n in s.notes)

    if (
        source.attacks != score.attacks
        or source.clock != score.clock
        or source.bars != score.bars
        or starts(source) != starts(score)
    ):
        raise ValueError("A length edit changed identity, evidence or position")


def issue(job):
    source, weights, digest, feature, dest = job
    score = Score.load(source)
    model = load(weights, digest)
    curves = np.load(feature, allow_pickle=False) if feature is not None else None
    for name, revised in readings(score, model, curves):
        fixed(score, revised)
        folder = dest / name
        dump(folder / "attempt.json", edition(revised, folder))
    return len(score.notes), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(kind, root, digest, fit, fit_seal, out, workers):
    observed = signed(root, digest)
    models = signed(fit, fit_seal)
    inputs = [
        root / "seal.json",
        fit / "seal.json",
        Path(__file__),
        Path("scripts/gatescore_observe.py"),
        Path("scripts/duet_data.py"),
        Path("symphony/score.py"),
        Path("symphony/transcribe.py"),
        *Path("experiments/gatescore").glob("*.py"),
        *Path("experiments/values").glob("*.py"),
        *(
            p
            for p in Path("symphony/engraving").glob("*.py")
            if p.stem not in ("clefs", "lily", "publish")
        ),
    ]
    pred = out / "predictions"
    jobs = []
    if kind == "quartet":
        split = checked(observed, root / "split.json")
        inputs.append(split)
        for key, row in json.loads(split.read_text()).items():
            if row["split"] != "study":
                continue
            for reading in ("assigned", "collapsed"):
                source = checked(observed, root / "examples" / key / (reading + ".json"))
                jobs.append((key + "-" + reading, source, None))
    else:
        for key, (source, _) in entries(kind == "live").items():
            jobs.append((key, source, checked(observed, root / (key + ".npy"))))
    folds = {}
    if kind == "chamber":
        assignment = checked(models, fit / "assignment.json")
        inputs.append(assignment)
        folds = json.loads(assignment.read_text())
        if set(folds) != {j[0] for j in jobs}:
            raise ValueError("Incomplete omitted-work fits")
    tasks = []
    for key, source, feature in jobs:
        path = checked(models, fit / folds.get(key, "model.json"))
        inputs.extend((source, path))
        if feature is not None:
            inputs.append(feature)
        tasks.append((source, path, file_sha256(path), feature, pred / key))
    methods = COMMON if kind == "quartet" else REAL
    outputs = [pred / key / m / "attempt.json" for key, _, _ in jobs for m in methods]
    lock = begin_run(
        Path.cwd(),
        out,
        inputs=inputs,
        outputs=[out / "resources.json", *outputs],
        output_dirs=[pred],
        settings={
            "corpus": kind,
            "primary": "full",
            "methods": methods,
            "fit": fit_seal,
            "source": digest,
            "workers": workers,
            "keys": [k for k, _, _ in jobs],
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    print("Freeze", lock.freeze_digest, flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        counts, rss = zip(*pool.map(issue, tasks), strict=True)
    dump(
        out / "resources.json",
        {
            "seconds": time.monotonic() - start,
            "peak_worker_kib": max(rss),
            "notes": sum(counts),
            "editions": len(outputs),
        },
    )
    seal = lock.seal()
    verify_run(Path.cwd(), out, seal)
    print("Prediction seal", kind, seal, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=("chamber", "quartet", "live"))
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("fit", type=Path)
    p.add_argument("fit_seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = p.parse_args()
    run(args.corpus, args.root, args.seal, args.fit, args.fit_seal, args.out, args.workers)
