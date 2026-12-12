"""One-way calibration and frozen evaluation on anonymous waveforms."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict
from time import perf_counter

import numpy as np

from edition.notation import Work
from edition.xml import write
from strings.adaptation import SHARED, Adjustment, calibrate, conditions, reconstruction, solve
from strings.audio import Spectra
from strings.notation import StringEdition, expression
from strings.notes import extract
from strings.players import FAMILIES, assemble, label_ids, roster
from strings.revisit import decorate, fine_timing, pickup_context
from strings.transcribe import CREDIT

MODES = ("roster", "audio")
PLAYERS = ("Cello", "Violin", "Viola", "Violin")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=lambda v: v.item())
        + "\n"
    )


def observations(audio, cache, listener):
    key = digest(audio)
    dest = cache / (key + ".npz")
    if not dest.exists():
        listener().extract(audio, dest)
    with np.load(dest) as f:
        if str(f["sha256"]) != key:
            raise ValueError("Acoustic input mismatch")
        data = dict(f)
    spec = Spectra(audio, data["tuning"][0])
    data = pickup_context(data, spec, cache, key)
    notes, grid, info = extract(data, spec)
    cols = [list(data["instruments"]).index(s.lower()) for s in FAMILIES]
    return spec, notes, grid, info, data["prob"][:, cols], data["env"]


def family_order(notes, probs, mode):
    if mode not in MODES:
        raise ValueError("Invalid information budget")
    return roster(notes, probs, PLAYERS if mode == "roster" else None)[0]


def fit_recording(audio, cache, listener):
    start = perf_counter()
    _, notes, _, _, probs, _ = observations(audio, cache, listener)
    result = {}
    for mode in MODES:
        families = family_order(notes, probs, mode)
        states = calibrate(notes, families, probs)
        result[mode] = {"families": families, "states": [asdict(s) for s in states]}
    return {"sha256": digest(audio), "seconds": perf_counter() - start, "fits": result}


def lock_events(notes, grid, info, fs, probs):
    # Drop excess peaks once. The experimental arms cannot choose different
    # notes when more than one voicing is possible.
    baseline = solve(notes, fs, probs, [SHARED] * len(fs))
    lines = [[n for j, n in enumerate(notes) if baseline.get(j) == i] for i in range(len(fs))]
    fine_timing(lines, info)
    candidates = sorted((notes[j] for j in baseline), key=lambda n: (n.x, -n.p, n.row))
    rows = [(n.row, n.a, n.b, n.p, n.x, n.y) for n in candidates]
    key = hashlib.sha256(
        json.dumps([rows, grid.bars.tolist(), grid.times.tolist()], default=float).encode()
    ).hexdigest()
    return candidates, key, rows


def predict(audio, cache, listener, local, foreign, output):
    started = perf_counter()
    spec, observed, grid, info, probs, env = observations(audio, cache, listener)
    result = {
        "sha256": digest(audio),
        "duration": len(spec.samples) / 16000,
        "analysis_seconds": perf_counter() - started,
        "modes": {},
    }
    if result["sha256"] in (local["sha256"], foreign["sha256"]):
        raise ValueError("Calibration audio reused as test")
    for mode in MODES:
        fs = family_order(observed, probs, mode)
        locked, hash_id, rows = lock_events(deepcopy(observed), grid, deepcopy(info), fs, probs)
        ids = label_ids(fs)
        folder = output / mode
        dump(
            folder / "candidates.json",
            {"events": rows, "bars": grid.bars.tolist(), "clock": grid.times.tolist()},
        )

        def load(source, mode=mode):
            return [Adjustment(**s) for s in source["fits"][mode]["states"]]

        variants = conditions(len(fs), load(local), load(foreign))
        result["modes"][mode] = {"families": fs, "candidates": hash_id, "arms": {}}
        for name, state in variants.items():
            tic = perf_counter()
            assigned = solve(locked, fs, probs, state)
            if set(assigned) != set(range(len(locked))):
                raise ValueError("The fixed candidate list changed during assignment")
            lines = [[n for j, n in enumerate(locked) if assigned[j] == k] for k in range(len(fs))]
            details = deepcopy(info)
            score = assemble(lines, ids, grid, details)
            decorate(score, details, spec)
            expression(score, details, env)
            ed = StringEdition(score, details, Work("Quartet excerpt", source=CREDIT))
            path = folder / (name + ".musicxml")
            write(ed, path)
            metrics = {
                "candidates": hash_id,
                "xml": digest(path),
                "parts": details["parts"],
                "assignment": [assigned[j] for j in range(len(locked))],
                "inference_seconds": perf_counter() - tic,
            }
            metrics.update(reconstruction(spec, locked, fs, assigned, state))
            metrics["total_seconds"] = perf_counter() - tic
            result["modes"][mode]["arms"][name] = metrics
    result["seconds"] = perf_counter() - started
    return result
