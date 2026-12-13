"""Secondary diagnosis of section overlap and absent attacks. No new hypotheses."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.section_headroom.audit import ARMS, actual
from experiments.section_headroom.matching import match, neighbors
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.parts import NTRAIN, PARTS

from .duet_data import dump
from .section_headroom_grade import PREDICTED, collapse
from .section_headroom_predict import DEST
from .sections_audio import bsed

OUT = Path("outputs/section-headroom/context")
GROUPS = ("Winds", "Brass", "Percussion", "Strings", "Other")


def marginal(parts, edges, issued, ranges):
    """Expand one class of active rows first or last, preserving all old slots."""
    flags = np.zeros((len(issued), len(GROUPS)), bool)
    for k, part in enumerate(PARTS):
        family = part.family if k < NTRAIN else "Other"
        flags[:, GROUPS.index(family)] |= issued[:, k]
    count = flags.sum(1)
    original = issued[:, :NTRAIN]

    def gains(mask):
        allowed = original | (ranges & mask[:, None])
        return np.bincount(parts[match(parts, edges, allowed) >= 0], minlength=NTRAIN)

    base = gains(np.zeros(len(count), bool))
    full = gains(count > 0)
    result = {
        "actual": base,
        "active": full,
        "activated": int(sum(count > 0)),
        "several": int(sum(issued.sum(1) > 1)),
    }
    for j, key in enumerate((*GROUPS, "Mixed")):
        in_group = (count > 1) if key == "Mixed" else (count == 1) & flags[:, j]
        first = gains(in_group) - base
        last = full - gains((count > 0) & ~in_group)
        if (last < 0).any() or (last > first).any():
            raise ValueError("Inconsistent family accounting")
        result[key] = np.column_stack([last, first])
    return result


def describe(ref, table):
    parts = ref[:, 3].astype(int)
    meta = table["meta"]
    edges = neighbors(ref, meta[:, 0], meta[:, 2])
    miss = ~np.array(list(map(bool, edges)))
    raw = table["raw"]
    none = ~np.array(list(map(bool, neighbors(ref, raw[:, 0], raw[:, 1]))))
    # A previous sustained candidate can mask a new onset, but it may be a
    # different instrument or an erroneous release. Do not count it as a hit.
    spans = np.zeros(len(ref), bool)
    repeat = np.zeros_like(spans)
    for j, (t, _, p, k) in enumerate(ref):
        spans[j] = np.any((meta[:, 0] < t - 0.1) & (meta[:, 1] >= t + 0.03) & (meta[:, 2] == p))
        gap = t - ref[:, 0]
        repeat[j] = np.any((gap > 0.001) & (gap <= 0.25) & (ref[:, 2] == p) & (parts == k))
    short = (ref[:, 1] - ref[:, 0]) <= 0.125 + 1e-8
    groups = {
        "missing": miss,
        "no_raw": none,
        "rescued_raw": miss & ~none,
        "short": short,
        "short_missing": miss & short,
        "prior": spans,
        "prior_missing": miss & spans,
        "repeated": repeat,
        "repeated_missing": miss & repeat,
    }
    result = {name: np.bincount(parts[mask], minlength=NTRAIN) for name, mask in groups.items()}
    ranges = np.column_stack(
        [(meta[:, 2] >= p.low) & (meta[:, 2] <= p.high) for p in PARTS[:NTRAIN]]
    )
    for arm in ARMS:
        load = marginal(parts, edges, actual(meta, table[arm]), ranges)
        result.update({arm + "_" + k: v for k, v in load.items()})
    return result


def run(folder, seal, out):
    inputs = verify_run(Path.cwd(), folder, seal)
    keys = json.loads((folder / "freeze.json").read_text())["settings"]["keys"]
    waves = bsed()[48:]
    if keys != [file_sha256(p) for p in waves]:
        raise ValueError("Unrelated recordings")
    target = out / "report.json"
    files = [
        *map(Path, inputs),
        folder / "seal.json",
        *(ANNOTATIONS / (p.stem + ".csv") for p in waves),
        *(
            Path(f)
            for f in (
                "scripts/section_headroom_context.py",
                "scripts/section_headroom_grade.py",
                "scripts/section_headroom_predict.py",
                "scripts/duet_data.py",
                "scripts/sections_audio.py",
                "experiments/section_headroom/matching.py",
                "experiments/section_headroom/audit.py",
                "experiments/provenance/__init__.py",
                "orchestra/corpus.py",
                "orchestra/parts.py",
            )
        ),
    ]
    trial = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        outputs=[target],
        settings={"stage": "post-grade attribution", "prediction": seal},
    )
    rows = []
    for p, k in zip(waves, keys, strict=True):
        with np.load(folder / "tables" / (k + ".npz"), allow_pickle=False) as data:
            rows.append(describe(reference(p)[0], data))
    summary = {
        "total": collapse(rows),
        "excerpts": {str(13 + j): collapse(rows[4 * j : 4 * j + 4]) for j in range(8)},
    }
    dump(target, summary)
    digest = trial.seal()
    verify_run(Path.cwd(), out, digest)
    print("Attribution", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=DEST)
    p.add_argument("--seal", default=PREDICTED)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    run(args.tables, args.seal, args.out)
