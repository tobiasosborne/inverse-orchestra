"""Train a distribution of gestures on the eight designated dry KRAISLER tracks."""

import numpy as np
import soundfile as sf

from experiments.bow.transitions import RATE, eligible, examples
from experiments.phrase.dynamics import learn

from .duet_data import DEV
from .phrase_data import OUT, sha, write
from .transition_fit import BANK, ids, notes

FILE = OUT / "motion.npz"


def main():
    rows = []
    sources = {}
    for k in ids("train"):
        sample = DEV / f"{k}_VN_dry.wav"
        audio, r = sf.read(sample)
        if r != RATE or audio.ndim != 1:
            raise ValueError("Expected mono violin")
        annotations = notes(k)
        x, y = examples(audio, annotations)
        index = eligible(annotations)
        rows.append((index, x, y))
        sources[k] = {
            "audio": sha(sample),
            "notes": sha(DEV / f"{k}_notes_VN.csv"),
            "pairs": len(x),
        }
    model = learn(rows)
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(FILE, **model)
    print(
        "bank",
        sha(FILE),
        model["support"],
        model["explained"],
        np.linalg.svd(model["carry"], compute_uv=False),
    )
    write(
        OUT / "fit.json",
        {
            "sources": sources,
            "sha256": sha(FILE),
            "context": sha(BANK),
            "support": model["support"].tolist(),
            "variance": float(model["explained"]),
        },
    )


if __name__ == "__main__":
    main()
