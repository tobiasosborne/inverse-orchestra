"""Issue key paths and unengraved spelling suggestions before releasing answers."""

import argparse
import resource
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.orthography import load, propose, rekey
from experiments.orthography.decode import FIFTHS, baseline, infer, likelihood, modes
from experiments.orthography.evidence import Evidence, distributions
from experiments.orthography.spelling import STANDARD
from experiments.provenance import begin_run, verify_run
from symphony.engraving.pitch import NATURALS, STEPS
from symphony.score import Attack, Bar, Chair, Score, Written

from .duet_data import dump
from .orthography_inputs import CONDITIONS, checked, material, signed, simulate, subset

ARMS = ("original", "one", "fixed", "independent", "local")
SPELL = (*ARMS, "shuffled", "proposed")


def neutral(data):
    """Use one neutral desk per input line, with spare desks for overlapping unisons."""
    edges = data.edges
    bars = tuple(
        Bar(int(a), int(b), int(n), int(d))
        for a, b, (n, d, _) in zip(edges[:-1], edges[1:], data.meter, strict=True)
    )
    attacks, notes = [], []
    ends = defaultdict(list)
    busy = defaultdict(list)
    spans = {}
    lines = 1 + int(data.notes[:, 3].max(initial=0))
    for i, (start, stop, pitch, staff, seconds, confidence) in enumerate(data.notes):
        a, b, p = int(start), int(stop), int(pitch)
        # Preserve every altered attack. Never merge multiple observations
        # of the same key at the same time.
        previous = ends[staff, p]
        layer = next((k for k, end in enumerate(previous) if end <= a), len(previous))
        if layer == len(previous):
            previous.append(b)
        previous[layer] = b
        chair = Chair(8, int(staff) + 1 + layer * lines)
        t = a / 48
        attacks.append(Attack(t, t + float(seconds), p, chair, 75, float(confidence), 1.0, i))
        key = chair, a, b
        if key not in spans:
            voices = busy[chair]
            j = next((k for k, end in enumerate(voices) if end <= a), len(voices))
            if j == len(voices):
                voices.append(b)
            voices[j] = b
            spans[key] = j + 1
        notes.append(Written(i, a, b, spans[key]))
    return Score(
        bars, ((0, 0.0), (bars[-1].stop, bars[-1].stop / 48)), tuple(attacks), tuple(notes)
    )


def path(score):
    return np.array([b.fifths for b in score.bars]), np.array(
        [int(b.mode == "minor") for b in score.bars]
    )


def shuffled(steps, pc, key, mode):
    """Permute contextual choices within identical pitch classes and predicted keys."""
    group = pc + 12 * (key + 7 + 15 * mode)
    rng = np.random.default_rng(591)
    result = steps.copy()
    for k in np.unique(group):
        idx = np.flatnonzero(group == k)
        result[idx] = steps[rng.permutation(idx)]
    return result


def readings(score, model):
    data = Evidence.from_score(score)
    profile, activity = distributions(data)
    local = likelihood(profile, activity, model.profile).argmax(axis=1)
    fixed = rekey(score)
    proposed = rekey(score, model)
    if replace(proposed, bars=score.bars) != score or any(
        replace(b, fifths=0, mode="major") != a
        for a, b in zip(score.bars, proposed.bars, strict=True)
    ):
        raise ValueError("A key prediction changed other score fields")
    paths = [
        baseline(data),
        infer(data, model.profile, one=True),
        path(fixed),
        (FIFTHS[local], modes(profile, local)),
        path(proposed),
    ]
    keys, mode = (np.array(a, dtype=np.int8) for a in zip(*paths, strict=True))
    bar = np.searchsorted(data.edges, data.notes[:, 0], side="right") - 1
    pitch = data.notes[:, 2].astype(int)
    pc = pitch % 12
    written = STANDARD[keys[:, bar] + 7, mode[:, bar], pc]
    suggestions = propose(proposed, model)
    steps = np.array([STEPS.index(v[0]) for v in suggestions], int)
    check = [
        12 * (octave + 1) + NATURALS[STEPS.index(step)] + alter
        for step, alter, octave in suggestions
    ]
    if not np.array_equal(check, pitch):
        raise ValueError("Proposal transposed a sounding note")
    control = shuffled(steps, pc, keys[-1, bar], mode[-1, bar])
    return keys, mode, np.vstack([written, control, steps]).astype(np.int8)


@lru_cache(maxsize=1)
def checkpoint(location, digest):
    return load(location, digest)


def issue(job):
    source, model, digest, dest = job
    meter, notes = material(source)
    fitted = checkpoint(model, digest)
    arrays = {}
    for condition in CONDITIONS:
        data, trace = simulate(meter, notes, condition)
        keys, mode, steps = readings(neutral(data), fitted)
        arrays[condition + "_notes"] = data.notes[:, :4].astype(np.int32)
        arrays[condition + "_trace"] = trace.astype(np.int32)
        arrays[condition + "_keys"] = keys
        arrays[condition + "_mode"] = mode
        arrays[condition + "_steps"] = steps
    np.savez_compressed(dest, **arrays)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(root, seal, model, digest, out, workers):
    load(model, digest)
    manifest = signed(root, seal)
    rows = subset(root, seal, ("test", "transfer"))
    jobs = []
    for key in sorted(r["key"] for r in rows):
        source = checked(manifest, root / "inputs" / (key + ".npz"))
        jobs.append((source, model, digest, out / "forecasts" / source.name))
    files = [
        root / "seal.json",
        root / "panel.json",
        model,
        Path(__file__),
        Path("scripts/orthography_inputs.py"),
        Path("symphony/score.py"),
        Path("symphony/quantize.py"),
        Path("symphony/engraving/pitch.py"),
        Path("orchestra/notation.py"),
        Path("orchestra/parts.py"),
        *Path("experiments/orthography").glob("*.py"),
        *(job[0] for job in jobs),
    ]
    lock = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        outputs=[out / "resources.json", *(job[-1] for job in jobs)],
        output_dirs=[out / "forecasts"],
        settings={
            "workers": workers,
            "panel": seal,
            "arms": ARMS,
            "spell": SPELL,
            "conditions": CONDITIONS,
            "primary": "local",
            "checkpoint": digest,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    print("Freeze", lock.freeze_digest, flush=True)
    (out / "forecasts").mkdir()
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        peak = max(pool.map(issue, jobs, chunksize=2))
    dump(out / "resources.json", {"seconds": time.monotonic() - start, "peak_worker_kib": peak})
    digest = lock.seal()
    verify_run(Path.cwd(), out, digest)
    print("Forecast seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("panel_seal")
    p.add_argument("model", type=Path)
    p.add_argument("digest")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    run(args.root, args.panel_seal, args.model, args.digest, args.out, args.workers)
