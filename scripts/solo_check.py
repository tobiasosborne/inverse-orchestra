"""Measure the first featured-singer reading against the already known independent proxy."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.score import Score

from .duet_data import dump
from .mahler_check import FPS, roll, spectrum, warp
from .mahler_reference_proxy import midi_roll
from .singing_proxy import compare, sample, vocal_roll
from .solo_transfer import HOME, OUT

MIDI = Path("data/grading/4.mid")
DIGEST = "c052b61bb24f76fd87664b1a00d6869d2eb975075948f631c7acf37dbaf68d42"


def compare_voice(wave, estimates, ledger, methods):
    reference = midi_roll(MIDI)
    voices = vocal_roll(MIDI)
    index = warp(spectrum(wave), reference)
    n = len(index)
    expected = voices[index]
    targets = {
        "aligned": expected,
        "shifted": np.roll(expected, 30 * FPS, axis=0),
        "linear": voices[np.linspace(0, len(voices) - 1, n).round().astype(int)],
    }
    found = Score.load(ledger).attacks
    pitched = [(a.start, a.end, a.pitch) for a in found if a.part in (12, 13)]
    readings = {"orchestra": roll(pitched, n)}
    counts = {"orchestra": len(pitched)}
    with np.load(estimates, allow_pickle=False) as data:
        if set(data.files) != {name + "_" + k for name in methods for k in ("pitch", "notes")}:
            raise ValueError("Incomplete list of control forecasts")
        for name in methods:
            readings[name] = sample(data[name + "_pitch"], n)
            counts[name] = len(data[name + "_notes"])
    return {
        "frames": n,
        "notes": counts,
        "comparisons": {
            k: {m: compare(x, y) for m, y in targets.items()} for k, x in readings.items()
        },
    }


def evaluate(digest, out):
    predictions = verify_run(Path.cwd(), OUT, digest)
    cfg = json.loads((OUT / "freeze.json").read_bytes())["settings"]
    verify_run(Path.cwd(), HOME, cfg["source"])
    wav = HOME / "performance.wav"
    if file_sha256(wav) != cfg["audio"]:
        raise ValueError("Different recording")
    if file_sha256(MIDI) != DIGEST:
        raise ValueError("Different MIDI performance")
    estimates = OUT / "reading" / "estimates.npz"
    ledger = OUT / "reading" / "original" / "ledger.json"
    if not {str(estimates), str(ledger)} <= predictions.keys():
        raise ValueError("Incomplete first performances")
    target = out / "report.json"
    record = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            MIDI,
            wav,
            estimates,
            ledger,
            OUT / "seal.json",
            "scripts/mahler_check.py",
            "scripts/mahler_reference_proxy.py",
            "scripts/singing_proxy.py",
            "scripts/duet_data.py",
            "scripts/solo_transfer.py",
            "symphony/score.py",
        ],
        outputs=[target],
        settings={"forecast": digest, "primary": cfg["primary"], "rate": FPS},
    )
    scores = compare_voice(wav, estimates, ledger, cfg["methods"])
    dump(target, scores | {"primary": cfg["primary"]})
    signature = record.seal()
    verify_run(Path.cwd(), out, signature)
    for k, m in scores["comparisons"].items():
        print(k, scores["notes"][k], round(m["aligned"]["pitch_set_f1"], 4))
    print("Proxy seal", signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("digest")
    p.add_argument("--out", type=Path, default=Path("outputs/aria/concert-grade"))
    a = p.parse_args()
    evaluate(a.digest, a.out)
