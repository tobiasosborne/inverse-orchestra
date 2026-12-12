"""Generate passage-held-out detector priors for stacking using the 40 training takes."""

from pathlib import Path

import numpy as np

from experiments.provenance import file_manifest, manifest_digest
from orchestra.corpus import ANNOTATIONS, material, reference
from orchestra.evidence import features, posteriors
from orchestra.train import fit, targets

DEST = Path("runs/resonance/oof")


def main():
    paths = material("train")
    sources = [
        *paths,
        *(ANNOTATIONS / (p.stem + ".csv") for p in paths),
        "scripts/resonance_oof.py",
        "orchestra/train.py",
        "orchestra/evidence.py",
        "orchestra/parts.py",
        "orchestra/corpus.py",
    ]
    key = manifest_digest(file_manifest(Path.cwd(), sources))
    rows = []
    for path in paths:
        d = dict(np.load(path))
        rows.append((features(d)[0], targets(d["meta"], reference(path)[0])))
    DEST.mkdir(exist_ok=True, parents=True)
    for k in range(5):
        # Hold every take of two complete excerpts out of the first-level fit.
        held = range(k * 8, k * 8 + 8)
        model = fit([row for i, row in enumerate(rows) if i not in held])
        for i in held:
            path = paths[i]
            d = dict(np.load(path))
            real, prior = posteriors(d, model)
            np.savez_compressed(
                DEST / path.name, sha256=d["sha256"], real=real, prior=prior, key=key
            )
        print("held", k + 1, key, flush=True)


if __name__ == "__main__":
    main()
