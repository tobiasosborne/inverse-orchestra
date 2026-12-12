"""Training-set checks of grouping, chair supervision and nested threshold transfer."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.polyphony.acoustic import Observations
from experiments.polyphony.match import labels
from experiments.polyphony.select import Proposals, select
from experiments.provenance import verify_run
from experiments.sections.fit import labels as loose
from orchestra.corpus import reference
from orchestra.grade import counts, summarize
from scripts.polyphony_nested import NEST
from scripts.polyphony_prepare import OBS, variants
from scripts.polyphony_priors import panel


def sweep(o, detector, acoustic, ref):
    scores = {}
    for weight in (0.0, 0.25, 0.35, 0.5, 0.75, 1.0):
        combined = (1 - weight) * detector + weight * acoustic
        q = combined[:, :, 0].copy()
        q[:, 6] = o.support * o.prior[:, 6]
        second = combined[:, :, 1].copy()
        second[:, 6] = 0
        row = Proposals(o.meta, o.support, o.prior, o.present, q, second, False)
        accepted = list(select(row, 0.16, additional=True))
        i, k, level = map(np.array, zip(*accepted, strict=True))
        estimates = np.column_stack([o.meta[i, :3], k])
        copies = second[i, k.clip(max=11)] * (k < 12)
        for t in (0.16, 0.19, 0.22, 0.24, 0.25, 0.27, 0.30):
            keep = level >= t
            for d in (None, 0.20, 0.30, 0.40):
                active = estimates[keep]
                if d is not None:
                    active = np.vstack([active, estimates[keep & (copies >= d)]])
                key = f"w{weight:.2f}-t{t:.2f}-d{d}"
                scores[key] = counts(ref, active)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation_seal")
    parser.add_argument("nested_seal")
    args = parser.parse_args()
    verify_run(Path.cwd(), OBS, args.observation_seal)
    verify_run(Path.cwd(), NEST, args.nested_seal)
    records = []
    timing = []
    for p in panel("train"):
        stereo, mono = variants(p)
        with np.load(stereo) as z:
            use = mono if bool(z["native"]) else stereo
        ref, rows = reference(p)
        for kind, path in enumerate((stereo, mono)):
            o = Observations.load(path)
            a = labels(o.meta, ref, strength=o.support, desks=[row["part"] for row in rows])
            b = loose(o.meta, ref)
            timing.append([kind, len(a), int(a.sum()), int((a >= 2).sum()), int((b >= 2).sum())])
            if path == use:
                with np.load(NEST / "scores" / path.name) as z:
                    records.append(sweep(o, z["detector"], z["acoustic"], ref))
    report = {
        "native": {k: summarize(np.sum([x[k] for x in records], axis=0)) for k in records[0]},
        "counts": [np.sum(timing[i::2], axis=0).tolist() for i in (0, 1)],
    }
    output = Path("outputs/polyphony/training.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(report["counts"])
    for key in ("w0.25-t0.25-dNone", "w0.35-t0.24-dNone", "w0.35-t0.24-d0.4"):
        print(key, report["native"][key])


if __name__ == "__main__":
    main()
