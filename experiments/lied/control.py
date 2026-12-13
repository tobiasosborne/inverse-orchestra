"""Preserved 25 Hz singing ensemble and an explicit conversion of frames to notes."""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from experiments.provenance import file_sha256
from experiments.singing import FPS
from experiments.singing.read import Reader, voiced

from .audio import prepare

CALIBRATION = Path("runs/singing/cuts/calibration.json")
CAL_SHA = "de2e752b5e073185ed3d0f9d025f3dbed1d81eb4a7b41d9a58352a345a607be8"


def sources():
    if file_sha256(CALIBRATION) != CAL_SHA:
        raise ValueError("The fixed singing calibration changed")
    return [(Path(k), v) for k, v in sorted(json.loads(CALIBRATION.read_text())["models"].items())]


def original(device):
    return Reader(sources(), device)


def contours(reader, audio, sr):
    x, n = prepare(audio, sr)
    return reader.track(x)["ensemble"][:, :n]


def notes_from_track(track, cut, smooth=3, minimum=2):
    """Median-filter the winning pitch, round, group, then drop very short runs."""
    pitch = np.rint(median_filter(voiced(track, cut), size=smooth, mode="nearest"))
    bounds = np.r_[0, np.flatnonzero(np.diff(pitch) != 0) + 1, len(pitch)]
    notes = []
    for a, b in itertools.pairwise(bounds):
        if pitch[a] > 0 and b - a >= minimum:
            notes.append((a / FPS, b / FPS, pitch[a], float(track[0, a:b].mean())))
    return np.asarray(notes, np.float64).reshape(-1, 4)


def stabilize(track, width):
    """Vote for a nominal semitone with confidence-weighted Gaussian kernels in pitch and time."""
    from scipy.ndimage import gaussian_filter1d

    from experiments.singing import PITCH_MAX, PITCH_MIN

    voice, pitch = track
    candidates = np.arange(PITCH_MIN, PITCH_MAX + 1, dtype=np.float32)
    weights = np.exp(-0.5 * ((pitch[None] - candidates[:, None]) / 0.72) ** 2)
    smooth = gaussian_filter1d(weights * voice, width, axis=-1, mode="nearest")
    confidence = gaussian_filter1d(voice, width, mode="nearest")
    return np.stack((confidence, candidates[smooth.argmax(0)]))
