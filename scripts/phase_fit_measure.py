"""Measure physically held audio without opening a score or performance answer."""

import argparse
import json
import resource
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.phase_fit import METRICS, VERSION
from experiments.phase_fit.events import (
    DEFAULT,
    INTERVAL,
    METHODS,
    PITCHES,
    RATES,
    Reader,
    inventory,
)
from experiments.provenance import begin_run, file_sha256, verify_run

from .duet_data import dump
from .revision_data import CROSSFIT, DIGEST, _attack, panel

ROOT = Path("runs/phase-fit")
GRID = ROOT / "grid"
FIXED = ROOT / "controlled"
RAW = ROOT / "raw"
STAGES = {"grid": GRID, "controlled": FIXED, "raw": RAW}
LEDGERS = CROSSFIT / "predictions"
PRIOR = Path("runs/revision")
ROSTER = Path("runs/chamber/dev.json")
INPUTS = {
    CROSSFIT: DIGEST,
    PRIOR / "bank": "cac25c4e21e56831eee2eef0e62d5643f2344c5bcaf046aff04d27ce011eb5d7",
    PRIOR / "raw": "c8ea42ad9015c59280c06fcd23b916f9cb20f92f389e804cd03c71d255fc899f",
}


def pinned(root, files):
    """Check only the authorized members of a previous prediction set."""
    receipt = root / "seal.json"
    if file_sha256(receipt) != INPUTS[root]:
        raise ValueError("Changed prior predictions")
    h = json.loads(receipt.read_text())["outputs"]
    for p in files:
        if file_sha256(p) != h[str(p)]:
            raise ValueError("Invalid old observation")
    return [receipt, *files]


def sources():
    return [
        *sorted(Path("experiments/phase_fit").glob("*.py")),
        Path("experiments/provenance/__init__.py"),
        Path("experiments/provenance/cache.py"),
        Path("experiments/revision/tone.py"),
        Path("symphony/score.py"),
        Path("orchestra/parts.py"),
        *(
            Path("scripts") / (name + ".py")
            for name in ("chamber_data", "revision_data", "duet_data", "phase_fit_measure")
        ),
    ]


def inputs(stage, audio):
    paths = [*sources(), *audio.values()]
    if stage == "controlled":
        paths.extend(pinned(CROSSFIT, [LEDGERS / k / "unisons/ledger.json" for k in audio]))
        paths.extend(
            pinned(PRIOR / "bank", [PRIOR / "bank/trials" / k / "joint.json" for k in audio])
        )
    if stage == "raw":
        from experiments.chamber.listening import PASSES, Listening

        listener = Listening()
        paths.append(ROSTER)
        paths.extend(
            pinned(PRIOR / "raw", [PRIOR / "raw/features" / k / "joint.json" for k in audio])
        )
        paths.extend(
            Path("experiments") / (p + ".py")
            for p in (
                "chamber/listening",
                "chamber/trajectory",
                "sections/detect",
                "sections/views",
                "revision/detection",
                "revision/candidates",
                "revision/challenge",
                "revision/loss",
            )
        )
        for k, w in audio.items():
            cache = listener.bank.key(w)
            if cache.audio_sha256 != k:
                raise ValueError("Wrong audio")
            paths.extend([listener.bank.path(cache), *(listener.views.path(v, k) for v in PASSES)])
    return paths


def controlled(y, key, path):
    from symphony.score import Score

    archive = json.loads((PRIOR / "bank/trials" / key / "joint.json").read_text())
    score = Score.load(LEDGERS / key / "unisons/ledger.json")
    reader = Reader(y, score.attacks)

    def test(options, exclude=(), controls=True):
        rows = reader.assess(options, exclude=exclude, controls=controls)
        return {name: x.ratios.tolist() for name, x in rows.items()}

    # Option roles and the old residual scores are never passed to the fit.
    probes = []
    for probe in archive["probes"]:
        notes = tuple(map(_attack, probe["notes"]))
        removed = test(notes, (probe["index"],))
        intact = test(notes, controls=False)
        probes.append({"missing": removed, "intact": intact})
    adds = {}
    substitutions = defaultdict(list)
    for j, e in enumerate(archive["edits"]):
        if e["kind"] == "add":
            adds[j] = test([_attack(e["notes"][0])])
        if e["kind"] == "pitch":
            substitutions[e["indices"][0]].append(j)
    switches = []
    for ix, ids in substitutions.items():
        rivals = [_attack(archive["edits"][j]["notes"][0]) for j in ids]
        result = test([score.attacks[ix], *rivals], (ix,), controls=False)
        switches.append({"ids": ids, "scores": result})
    dump(path / "trials.json", {"probes": probes, "adds": adds, "switches": switches})
    return [len(probes), len(adds), sum(len(j) for j in substitutions.values())]


def raw(y, key, wav, path):
    from experiments.chamber.listening import PASSES, Listening
    from experiments.revision.detection import propose

    listener = Listening()
    observations = listener.read(wav, key)
    views = [listener.views.load(v, key) for v in PASSES]
    seats = json.loads(ROSTER.read_text())[key]
    # Preserve the exact old cutoff and late proposals, including rounding.
    old = json.loads((PRIOR / "raw/features" / key / "joint.json").read_text())
    cut = old["cut"]
    count = []
    for side in ("late", "early"):
        pool = propose(observations, views, seats, 2 * cut if side == "late" else 0.0)
        ids = [j for j, n in enumerate(pool.trials) if (n.start >= cut) == (side == "late")]
        notes = tuple(pool.trials[j] for j in ids)
        prior = pool.evidence[ids]
        doc = {"cut": cut, "notes": [asdict(n) for n in notes], "prior": prior.tolist()}
        if side == "late" and (doc["notes"] != old["notes"] or doc["prior"] != old["prior"]):
            raise ValueError("Raw late observations disagree with the old experiment")
        reader = Reader(y, pool.primary, opening=side == "late")
        gains = reader.features(notes)
        if not np.isfinite(gains).all():
            raise ValueError("Invalid acoustic features")
        dump(path / (side + ".json"), doc)
        np.save(path / (side + ".npy"), gains, allow_pickle=False)
        count.append(len(notes))
    return count


def compute(job):
    key, wav, stage, path = job
    start = time.monotonic()
    path.mkdir(parents=True)
    y, rate = sf.read(wav, dtype="float32")
    if rate != DEFAULT.rate or y.ndim != 1 or file_sha256(wav) != key:
        raise ValueError("Expected authenticated native mono audio")
    if stage == "grid":
        result = inventory(y)
        np.savez_compressed(path / "grid.npz", **result)
        count = [len(result["starts"])]
    elif stage == "controlled":
        count = controlled(y, key, path)
    else:
        count = raw(y, key, wav, path)
    print(
        key[:9],
        count,
        round(time.monotonic() - start, 1),
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        flush=True,
    )


def run(stage, dest, workers):
    audio = panel()
    if len(audio) != 10:
        raise ValueError("Unexpected development panel")
    names = {
        "grid": ["grid.npz"],
        "controlled": ["trials.json"],
        "raw": ["late.json", "early.json", "late.npy", "early.npy"],
    }[stage]
    output = dest / "predictions"
    intent = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs(stage, audio),
        outputs=[output / k / n for k in audio for n in names],
        output_dirs=[output],
        settings={
            "stage": stage,
            "reader": VERSION,
            "workers": workers,
            "keys": sorted(audio),
            "plan": asdict(DEFAULT),
            "losses": METRICS,
            "pitches": PITCHES,
            "interval": INTERVAL,
            "edit_methods": METHODS,
            "rates": RATES,
            "gain_cutoff": 0.01,
            "primary": "held signed vs independent magnitude, late-only training, early and late additions",
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(compute, [(k, w, stage, output / k) for k, w in audio.items()]))
    seal = intent.seal()
    verify_run(Path.cwd(), dest, seal)
    print(stage, seal, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.stage, args.dest or STAGES[args.stage], args.workers)
