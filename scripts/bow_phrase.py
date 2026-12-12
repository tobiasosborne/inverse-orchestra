"""The same recording-specific harmonic test as the earlier oboe listening study."""

from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.recording import separate
from experiments.solo import RATE, analyze, level_match, loss, pitch, refine, render

from .duet_data import dump, sha

OUT = Path("outputs/bow")
ROOT = Path("runs/bow")


def main():
    source = ROOT / "validation/13_VN_dry.wav"
    x, r = sf.read(source, frames=8 * RATE)
    if r != RATE or x.ndim != 1:
        raise ValueError("Unexpected violin input")
    OUT.mkdir(exist_ok=True, parents=True)
    performance = separate(x, r).performance
    hz = pitch(performance)
    c, y, history = refine(performance, hz, analyze(performance, hz))
    np.savez_compressed(OUT / "phrase.npz", frequencies=hz, partials=c)
    with np.load(OUT / "phrase.npz") as controls:
        np.testing.assert_array_equal(
            render(controls["frequencies"], controls["partials"], len(x)), y
        )
    raw, ref, fit = level_match([x, performance, y])
    for name, samples in (
        ("original", raw),
        ("reference", ref),
        ("reconstruction", fit),
        ("listen", np.r_[ref, np.zeros(RATE), fit]),
    ):
        sf.write(OUT / (name + ".wav"), samples, r, subtype="PCM_24")
    report = {
        "input": sha(source),
        "frames": len(hz),
        "samples": len(x),
        "steps": history,
        "raw": loss(x, y),
    }
    dump(OUT / "reconstruction.json", report)
    print("first", history[0], "last", history[-1], "raw", report["raw"])


if __name__ == "__main__":
    main()
