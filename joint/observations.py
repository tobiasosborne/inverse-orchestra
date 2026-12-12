"""Signal-only estimates shared by all written-score proposals for one recording."""

from pathlib import Path

import numpy as np
import soundfile as sf

from inverse.analysis import dictionary, kernels, learn, propose, search, signal_features
from inverse.instruments import MODEL
from orchestra.evidence import decode_events, posteriors
from orchestra.pulse import make_grid

TMP = Path("runs/joint")
OUT = Path("outputs/joint")


def cache(path, features):
    from hashlib import file_digest

    dest = TMP / "cache" / (features.stem + ".npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    d = dict(np.load(features))
    if digest != str(d["sha256"]):
        raise ValueError(f"Acoustic cache mismatch {path}")
    if dest.exists() and str(np.load(dest)["sha256"]) == digest:
        return dest
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    y, pan, level, tau = signal_features(x, sr)
    pr, post = posteriors(d, dict(np.load("weights/sections.npz")))
    ev = decode_events(d, pr, post)
    if not ev:
        raise ValueError("No detected attacks")
    grid = make_grid(d["beat"], ev)
    model = np.load(MODEL)["envelopes"]
    kernel = kernels(float(d["tuning"][0]))
    D = dictionary(model, kernel)
    vec, opts, _base, _drums = propose(d, len(y))
    sol, res, _ = search(y, D, vec, opts, tau, 2)
    tuned, balance, _gain = learn(y, pan, D, kernel, res, sol, vec, model)
    print(path.stem, len(y), len(ev), flush=True)
    np.savez(
        dest,
        y=y,
        pan=pan.astype("f2"),
        level=level,
        pr=pr,
        post=post.astype("f"),
        model=tuned,
        balance=balance,
        tau=tau,
        grid=grid.times,
        bars=grid.bars,
        tuplets=sorted(grid.tuplets),
        meta=d["meta"],
        tuning=d["tuning"][0],
        beat=d["beat"],
        env=d["env"],
        repair=d["repair"],
        drum=d["drum"],
        rate=sr,
        seconds=len(x) / sr,
        sha256=digest,
    )
    return dest


def load(path):
    from orchestra.pulse import Grid

    d = dict(np.load(TMP / "cache" / path.name))
    d["initial"] = Grid(d["grid"], d["bars"], set(d["tuplets"].astype(int)))
    d["base"] = decode_events(d, d["pr"], d["post"])
    d["baseline_grid"] = d["initial"]
    if d["initial"].times[-1] > float(d["seconds"]) + 5:
        # The front end sometimes reports a final sustain longer than the
        # input. Leave the historical comparison intact but censor the search.
        from dataclasses import replace

        bounded = [
            replace(n, end=min(n.end, float(d["seconds"])))
            for n in d["base"]
            if n.start < d["seconds"]
        ]
        d["initial"] = make_grid(d["beat"], bounded)
    return d


def material(split):
    if split == "mahler":
        return [(Path(f"data/mahler/{i}.mp3"), Path(f"runs/mahler/{i}.npz")) for i in "12345"]
    from orchestra.corpus import material as paths

    root = Path("data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz")
    return [(root / (p.stem + ".wav"), p) for p in paths(split)]


if __name__ == "__main__":
    import sys

    for split in sys.argv[1:] or ["dev", "mahler", "train", "test"]:
        for path, feat in material(split):
            cache(path, feat)
