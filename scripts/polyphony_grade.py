"""Read labels only after checking every prediction against the externally retained seal."""

import argparse
import json
from collections import defaultdict
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from experiments.provenance import file_manifest, file_sha256, verify_run
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.grade import counts, summarize
from scripts.polyphony_round import paths


def subsets(events, desks):
    """Distinguish a repeated pitch, a second desk and a second instrument."""
    same = defaultdict(set)
    different = defaultdict(set)
    sequence = defaultdict(set)
    for (a, _, p, k), chair in zip(events[:, :4], desks, strict=True):
        same[a, p, k].add(chair)
        different[a, p].add(int(k))
        sequence[p, k].add(a)
    copies = [(a, a, p, k) for (a, p, k), voices in same.items() if len(voices) >= 2]
    pairs = [
        (a, a, p, 32 * u + v)
        for (a, p), parts in different.items()
        for u, v in combinations(sorted(parts), 2)
    ]
    fast = [
        (a, b, p, k)
        for (p, k), starts in sequence.items()
        for a, b in pairwise(sorted(starts))
        if 0.024 - 1e-8 <= b - a <= 0.160 + 1e-8
    ]
    return tuple(np.asarray(z, dtype=float).reshape(-1, 4) for z in (copies, pairs, fast))


def repeated(truth, heard):
    if not len(truth) or not len(heard):
        return [0, len(heard), len(truth)]
    good = (truth[:, None, 2:] == heard[:, 2:]).all(axis=-1)
    good &= (abs(truth[:, None, :2] - heard[:, :2]) <= 0.05000001).all(axis=-1)
    hits = maximum_bipartite_matching(csr_matrix(good), perm_type="column")
    return [int(np.sum(hits >= 0)), len(heard), len(truth)]


def measure(ref, details, heard):
    second, pairs, fast = subsets(heard, heard[:, 4])
    return {
        "section": counts(ref, heard).tolist(),
        "pitch": counts(ref, heard, section=False).tolist(),
        "fine": counts(ref, heard, tol=0.05).tolist(),
        "release": counts(ref, heard, offset=True).tolist(),
        "copies": counts(details[0], second).tolist(),
        "pairs": counts(details[1], pairs).tolist(),
        "rapid": repeated(details[2], fast),
    }


def pool(records):
    return {
        name: {k: summarize(np.sum([r[name][k] for r in records], axis=0)) for k in row}
        for name, row in records[0].items()
    }


def paired(groups):
    draws = np.random.default_rng(1347).integers(len(groups), size=(20000, len(groups)))

    def samples(name):
        values = np.array(
            [[g[name]["section"][k] for k in ("correct", "predicted", "reference")] for g in groups]
        )
        t, p, r = values[draws].sum(axis=1).T
        return 2 * t / np.maximum(1, p + r)

    main = samples("v2")
    return {name: np.quantile(main - samples(name), [0.025, 0.975]).tolist() for name in groups[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("seal")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    outputs = verify_run(Path.cwd(), args.run, args.seal)
    settings = json.loads((args.run / "freeze.json").read_text())["settings"]
    panel = paths(settings["split"])
    destination = args.output or Path("outputs/polyphony") / (args.run.name + ".json")
    if destination.exists():
        parser.error("Choose a fresh output file for a repeat grade.")
    rows = []
    for path in panel:
        key = file_sha256(path)
        location = args.run / (key + ".npz")
        if file_sha256(location) != outputs[str(location.resolve().relative_to(Path.cwd()))]:
            raise ValueError(f"Unverified prediction {key}")
        ref, labels = reference(path)
        details = subsets(ref, [r["part"] for r in labels])
        with np.load(location) as z:
            if set(z.files) != set(settings["arms"]):
                raise ValueError(f"Unexpected variants in {key}")
            rows.append({name: measure(ref, details, z[name]) for name in settings["arms"]})
    groups = {panel[i].stem[:7]: pool(rows[i : i + 4]) for i in range(0, len(rows), 4)}
    data = {
        "status": "development",
        "seal": args.seal,
        "settings": settings,
        "total": pool(rows),
        "passages": groups,
        "takes": dict(zip([p.stem for p in panel], rows, strict=True)),
        "v2_minus_each_95": paired(list(groups.values())) if len(groups) >= 5 else {},
        "references": file_manifest(Path.cwd(), [ANNOTATIONS / (p.stem + ".csv") for p in panel]),
    }
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("x") as file:
        json.dump(data, file, sort_keys=True, indent=2)
    print("variant                  section  pitch  50ms release copies pairs  rapid")
    for name, row in data["total"].items():
        print(f"{name:25}", " ".join(f"{r['f1'] * 100:6.2f}" for r in row.values()))


if __name__ == "__main__":
    main()
