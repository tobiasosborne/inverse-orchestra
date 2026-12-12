"""Diagnostic spectral transfer. Hold out three development pieces from every fit."""

import json

import numpy as np
import soundfile as sf
import soxr
import torch

from experiments.bow.analysis import H, hz, norm
from experiments.bow.network import predict
from experiments.duet.players import SOURCE, closest, fit

from .bow_phrase import OUT, ROOT
from .bow_play import BANK, renderer
from .bow_train import data
from .duet_data import dump


def static(voice, controls):
    # Approximate the original 56 ms attack-to-body crossfade, before vibrato,
    # added noise or the volume-dependent performance tilt.
    p, age = controls[:, :2].T
    options = {v: closest(voice, v)[0] for v in np.unique(p)}
    shape = np.stack([options[v] for v in p])
    w = np.exp(-age[:, None] / 0.056)
    return np.pad(shape[:, 0] * w + shape[:, 1] * (1 - w), ((0, 0), (0, 8)))


def measurement(actual, estimate, mask, ids):
    truth = actual * mask
    truth /= norm(truth)
    pred = estimate * mask
    pred /= norm(pred)
    error = (abs(20 * np.log10(np.maximum(0.001, truth) / np.maximum(0.001, pred))) * mask).sum(
        axis=1
    ) / mask.sum(axis=1)
    energy = ((truth - pred) ** 2).sum(axis=1)
    # Each note gets one vote, regardless of duration.
    return np.mean(
        [[np.mean(error[ids == k]), np.mean(energy[ids == k])] for k in np.unique(ids)], axis=0
    )


def main():
    torch.set_num_threads(2)
    performer = renderer()
    with np.load(BANK) as f:
        baseline = {k.removeprefix("violin_"): f[k] for k in f if k.startswith("violin_")}
    events = np.load(BANK.parent / "performance.npz")["events"]
    clean, r = sf.read(ROOT / "validation" / "13_VN_dry.wav")
    clean_bank = fit(soxr.resample(clean, r, SOURCE), events[events[:, 3] == 1], False)
    scores = {}
    for i, frames in data("dev").items():
        if i == 13:
            continue
        selected = frames[(frames[:, 6] > 0.60) & (frames[:, 5] > -20)]
        ids = selected[:, 0]
        controls = selected[:, 1:6]
        actual = selected[:, 7:47]
        mask = (hz(controls[:, 0:1] + controls[:, 3:4] / 100) * H < 7200) & (H <= 32)
        # Compare the same model with idealized rather than measured controls.
        neutral = controls.copy()
        neutral[:, 3] = 12
        neutral[:, 4] = 0
        predictions = {
            "original": static(baseline, controls),
            "isolated": static(clean_bank, controls),
            "neural_neutral": predict(performer.net, neutral)[0],
            "neural_measured": predict(performer.net, controls)[0],
        }
        record = {k: measurement(actual, est, mask, ids).tolist() for k, est in predictions.items()}
        scores[str(i)] = {"notes": len(np.unique(ids)), "frames": len(selected), "scores": record}
        print(i, scores[str(i)]["notes"], {k: np.round(v, 4).tolist() for k, v in record.items()})
    result = {
        k: np.mean([s["scores"][k] for s in scores.values()], axis=0).tolist() for k in record
    }
    print(json.dumps(result, indent=2))
    dump(OUT / "evaluation.json", {"tracks": scores, "means": result})


if __name__ == "__main__":
    main()
