"""Post-seal diagnostic. How many reference onsets even have an eligible proposal?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.foundation.candidates import LOW, inventory
from experiments.provenance import file_sha256
from experiments.provenance.history import verify_history
from experiments.sections.views import VIEWS, Views
from orchestra.corpus import SPLIT, reference
from orchestra.parts import PARTS
from symphony.score import Attack, Chair

from .duet_data import dump
from .duet_metrics import pair
from .sections_audio import bsed


def capacity(notes, rows, part):
    """Match each reference once to any legal row for the chosen role.

    Each set includes all earlier sets. This ceiling ignores false positives,
    temporal competition and any need to assign another section.
    """
    refs = notes[notes[:, 3] == part]
    observed = rows.direct[:, 2] == 0
    legal = (rows.meta[:, 2] >= PARTS[part].low) & (rows.meta[:, 2] <= PARTS[part].high)
    views = abs(rows.direct[:, 2]) <= 1
    masks = {
        "joint": rows.owners[:, LOW.index(part)] >= 0,
        "any_section": observed,
        "plus_views": views,
        "plus_octaves": np.ones(len(rows.meta), bool),
    }
    return {
        key: len(pair(refs, rows.meta[mask & legal], player=False)) for key, mask in masks.items()
    } | {"target": len(refs)}


def restore(rows):
    return tuple(
        Attack(a, b, int(p), Chair(int(k), int(d)), int(v), c, r, int(j))
        for a, b, p, k, d, v, c, r, j in rows
    )


def audit(root, seal, out):
    verify_history(Path.cwd(), root, seal)
    bank = Views()
    result = {"prediction_seal": seal, "source": file_sha256(Path(__file__))}
    manifest = json.loads((root / "freeze.json").read_text())["inputs"]
    for split, ids in SPLIT.items():
        counts = {"cello": Counter(), "bass": Counter()}
        for path in bsed():
            if int(path.name[5:7]) not in ids:
                continue
            key = file_sha256(path)
            if any(
                file_sha256(bank.path(v, key))
                != manifest[str(bank.path(v, key).relative_to(Path.cwd()))]
                for v in VIEWS
            ):
                raise ValueError("Altered candidate evidence")
            with np.load(root / "predictions" / (key + ".npz")) as data:
                attacks = restore(data["joint"])
            rows = inventory(attacks, [bank.load(v, key) for v in VIEWS])
            ref = reference(path)[0]
            for part, label in zip(LOW, counts, strict=True):
                counts[label].update(capacity(ref, rows, part))
        result[split] = counts
        print(split, counts)
    verify_history(Path.cwd(), root, seal)
    if out.exists():
        if json.loads(out.read_text()) != result:
            raise ValueError("Preserve earlier audits")
    else:
        dump(out, result)
    print("Audit", file_sha256(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    audit(args.root, args.seal, args.out)
