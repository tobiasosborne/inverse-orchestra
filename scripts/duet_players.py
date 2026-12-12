"""Fit timbre from estimated stems and events of a new anonymous recording."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.duet.players import SOURCE, fit

from .duet_data import dump, sha


def coordination(events, beats):
    left = events[events[:, 3] == 0, 0]
    right = events[events[:, 3] == 1, 0]
    if not len(left) or not len(right):
        raise ValueError("Both players must be present")
    lag = right - left[abs(right[:, None] - left).argmin(axis=1)]
    pairs = lag[abs(lag) < 0.085]
    period = np.diff(beats)
    if len(period) < 4 or len(pairs) < 4:
        raise ValueError("Not enough shared pulses")
    center = np.median(pairs)
    jitter = 1.4826 * np.median(abs(pairs - center))
    stable = period.clip(0.65 * np.median(period), 1.35 * np.median(period))
    spread = stable.std() / stable.mean()
    memory = np.corrcoef(stable[1:], stable[:-1])[0, 1] if stable.std() > 1e-8 else 0.0
    return np.array([center, jitter, spread, np.nan_to_num(memory)])


def calibrate(directory):
    path = directory / "performance.npz"
    with np.load(path) as a:
        events = a["events"]
    analysis = directory / "analysis.json"
    fitted = {"timing": coordination(events, json.loads(analysis.read_text())["beats"])}
    inputs = {path.name: sha(path), analysis.name: sha(analysis)}
    for k, name in enumerate(("piano", "violin")):
        stem = directory / (name + ".wav")
        inputs[stem.name] = sha(stem)
        x, rate = sf.read(stem)
        if rate != SOURCE or x.ndim != 1:
            raise ValueError("Use the transcriber's 16 kHz estimates")
        voice = fit(x, events[events[:, 3] == k], k == 0)
        print(
            name,
            voice["examples"],
            voice["anchors"],
            voice["vibrato"],
            np.median(voice["controls"], axis=0),
        )
        fitted.update({name + "_" + k: v for k, v in voice.items()})
    model = directory / "players.npz"
    np.savez_compressed(model, **fitted)
    dump(directory / "players.json", {"inputs": inputs, "model": sha(model)})
    print(sha(model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    calibrate(parser.parse_args().directory)
