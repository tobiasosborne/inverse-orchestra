"""Post-grade diagnostics only. Never change a pitch, timing, prediction or reference."""

import json

import numpy as np
import soundfile as sf

from .duet_metrics import pair, summary, unisons
from .external_duet import METHODS, OUT, ROOT
from .external_duet_grade import grade, reference, window


def opening_peak(audio, rate):
    """Fixed 250–400 ms Hann window, zero-padded to one hertz bins."""
    segment = audio[round(rate * 0.25) : round(rate * 0.40)]
    spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment)), rate))
    return int(np.argmax(spectrum[1:1601]) + 1)


def inspect(truth, predicted):
    """Apply the same unison rule to predictions too, then check the matched pairs."""
    matches = pair(truth, predicted)
    mapping = dict(matches)
    expected = unisons(truth)
    proposed = {tuple(p) for p in unisons(predicted)}
    exact = sum((mapping.get(i), mapping.get(j)) in proposed for i, j in expected)
    ratios = []
    for i, j in matches:
        a, b, _, player = truth[i]
        if player == 0 and b > a:
            ratios.append((predicted[j, 1] - predicted[j, 0]) / (b - a))
    return exact, len(proposed), len(expected), ratios


def audit():
    grade()
    results = json.loads((OUT / "results.json").read_text())
    checks = {name: [] for name in METHODS}
    peaks = {}
    for entry in results["entries"]:
        truth = reference(ROOT / "grading" / (entry["id"] + ".csv"))
        key = entry["audio"]
        if entry["id"] in ("2420", "2466"):
            audio, rate = sf.read(ROOT / "audio" / (key + ".wav"))
            peaks[entry["id"]] = opening_peak(audio, rate)
        with np.load(OUT / "predictions" / (key + ".npz")) as z:
            for name in METHODS:
                checks[name].append(inspect(truth, window(z[name])))
    print("Opening peaks in Hz", peaks)
    for name, rows in checks.items():
        correct, estimated, targets, groups = zip(*rows, strict=True)
        unison = summary(sum(correct), sum(estimated), sum(targets))
        ratios = np.concatenate(groups)
        print(
            name, "unison pairs", unison, "matched piano", len(ratios), "median", np.median(ratios)
        )


if __name__ == "__main__":
    audit()
