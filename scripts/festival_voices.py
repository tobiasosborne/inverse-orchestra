"""Companion to the pre-acquisition choir evaluator. Count roles and explicit failures."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.choir_read import ROLES
from experiments.choir_read.infer import noteset
from experiments.provenance import begin_run, file_sha256, verify_run

from .choir_read_grade import split_proxy
from .concert_transfer import store
from .festival_choir import METHODS, PRIMARY, TRACK_FPS, grade, sample_set
from .festival_grade import DIGESTS
from .mahler_check import FPS, spectrum, warp
from .mahler_reference_proxy import midi_roll
from .singing_proxy import compare, sample, vocal_roll


def separate(pred, ref):
    if (
        pred.shape != ref.shape
        or pred.dtype != bool
        or ref.dtype != bool
        or pred.ndim != 3
        or pred.shape[0] != 4
        or pred.shape[-1] != 128
    ):
        raise ValueError("Expected four aligned voice rolls in concert pitch")
    estimates = pred.any(0)
    actual = ref.any(0)
    active = actual.any(1)
    exact = (actual == estimates).all(1) & active
    return {
        "roles": {role: compare(a, b) for role, a, b in zip(ROLES, pred, ref, strict=True)},
        "joint": compare(pred.reshape(-1, 128), ref.reshape(-1, 128)),
        "set": compare(estimates, actual),
        "voiced": int(active.sum()),
        "exact_voiced": int(exact.sum()),
        "silent_frames_with_calls": int((~active & estimates.any(1)).sum()),
        "missing_from_four_pitch_cap": int(np.maximum(0, actual.sum(1) - 4).sum()),
        "lost_to_unison_pooling": int(ref.sum() - actual.sum()),
    }


def run(root, seal, wav, reading, out):
    inputs = verify_run(Path.cwd(), root, seal)
    card = reading / "attempt.json"
    if str(card) not in inputs:
        raise ValueError("Missing sealed attempt")
    attempt = json.loads(card.read_bytes())
    if attempt["audio"] != file_sha256(wav):
        raise ValueError("Inconsistent waveform")
    path = reading / "evidence.npz"
    source = Path("data/grading/5.mid")
    if file_sha256(source) != DIGESTS[5]:
        raise ValueError("Unknown realization")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    records = [
        root / "seal.json",
        root / "freeze.json",
        card,
        wav,
        source,
        Path(__file__),
        *[
            Path("scripts") / (stem + ".py")
            for stem in (
                "festival_choir",
                "festival_grade",
                "choir_read_grade",
                "mahler_check",
                "singing_proxy",
                "mahler_reference_proxy",
                "concert_transfer",
            )
        ],
        "experiments/choir_read/__init__.py",
        "experiments/choir_read/infer.py",
        "experiments/singing/__init__.py",
    ]
    standard = None
    if "failure" not in attempt:
        if str(path) not in inputs or inputs[str(path)] != attempt["evidence"]:
            raise ValueError("Expected a complete sealed vocal prediction")
        standard = grade(root, seal, wav, reading, out / "pitch")
        records.extend((path, out / "pitch/seal.json", out / "pitch/report.json"))
    folder = out / "parts"
    dest = folder / "report.json"
    job = begin_run(
        Path.cwd(),
        folder,
        inputs=records,
        outputs=[dest],
        settings={
            "stage": "supplementary evaluation",
            "prediction": seal,
            "pitch": standard,
            "primary": PRIMARY,
        },
    )
    # Identical warping for all roles. Do not realign the estimated notes.
    idx = warp(spectrum(wav), midi_roll(source))
    ref = split_proxy(source, folder)[:, idx]
    if not np.array_equal(ref.any(axis=0), vocal_roll(source)[idx]):
        raise ValueError("Different role-wise and pooled targets")
    if standard is None:
        blank = np.zeros_like(ref)
        result = separate(blank, ref)
        result.update(failure=attempt["failure"], zero_scores=dict.fromkeys(METHODS, 0.0))
    else:
        with np.load(path, allow_pickle=False) as data:
            lines = data["lines"]
            if lines.shape != (4, attempt["frames"]) or not np.array_equal(lines, np.rint(lines)):
                raise ValueError("Role data is malformed")
            if not np.array_equal(noteset(lines), data[PRIMARY]):
                raise ValueError("Full-rate pitches and roles disagree")
            assigned = np.stack([sample(line, len(idx)) for line in lines])
            if not np.array_equal(assigned.any(axis=0), sample_set(data[PRIMARY], len(idx), FPS)):
                raise ValueError("Role sampling mismatch")
        if attempt["timebase_hz"] != TRACK_FPS:
            raise ValueError("Inconsistent clock")
        result = separate(assigned, ref)
        baseline = json.loads((out / "pitch/report.json").read_bytes())["comparisons"][PRIMARY][
            "aligned"
        ]
        if result["set"] != baseline:
            raise ValueError("Pitch score disagrees with role projection")
    store(dest, result)
    conclusion = job.seal()
    verify_run(Path.cwd(), folder, conclusion)
    print(
        "Performance-time pitch and role",
        result["set"]["pitch_set_f1"],
        result["joint"]["pitch_set_f1"],
    )
    print("Stage seal", conclusion)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("wav", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reading", default="chorus")
    args = p.parse_args()
    run(args.root, args.seal, args.wav, args.root / args.reading, args.out)
