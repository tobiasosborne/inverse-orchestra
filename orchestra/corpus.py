"""Only the trainer and evaluator import this module. The transcription path doesn't."""

import csv
from pathlib import Path

import numpy as np

from .parts import REF_NAMES

ANNOTATIONS = Path("data/bsed/BSED_1.0/03_NoteAnnotations/Note-Level-Alignment")
SPLIT = {"train": range(1, 11), "dev": range(11, 13), "test": range(13, 21)}


def material(split):
    paths = sorted(
        p
        for p in Path("runs/bsed").glob("BSED-*.npz")
        if int(p.name[5:7]) in SPLIT[split] and p.name[8] in "1234"
    )
    if len(paths) != 4 * len(SPLIT[split]):
        raise ValueError(f"Incomplete {split} set ({len(paths)} files)")
    return paths


def reference(path):
    with open(ANNOTATIONS / (path.stem + ".csv")) as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    notes = np.array(
        [
            (
                float(r["start_sec"]),
                float(r["end_sec"]),
                int(r["pitch"]),
                REF_NAMES[r["instrument"]],
            )
            for r in rows
        ]
    )
    return notes, rows
