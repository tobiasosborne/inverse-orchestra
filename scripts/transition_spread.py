"""Exploratory variation diagnostic on the saved test conditions, after grading."""

import numpy as np
import soundfile as sf

from experiments.bow.analysis import RATE
from experiments.bow.transitions import TIMES, measure

from .duet_data import dump
from .transition_fit import RESULT, ids, notes
from .transition_grade import targets
from .transition_predict import ARMS


def middle(trajectories):
    centers = trajectories[:, 0, TIMES == 0].ravel()
    low, median, high = np.percentile(centers, [25, 50, 75])
    return {
        "median": median,
        "iqr": high - low,
        "below_minus_four_db": float(np.mean(centers < -4)),
    }


def run():
    role = "test"
    source = targets(role)
    tracks = {}
    for key in ids(role):
        signal, rate = sf.read(source / (key + "_VN_dry.wav"))
        if rate != RATE:
            raise ValueError("Unexpected sample rate")
        with np.load(RESULT / role / (key + ".npz")) as f:
            reference = measure(signal, notes(key)[f["index"], 0])
            tracks[key] = {"recorded": middle(reference), **{arm: middle(f[arm]) for arm in ARMS}}
    mean = {k: float(np.mean([t[k]["iqr"] for t in tracks.values()])) for k in ("recorded", *ARMS)}
    dump(RESULT / "spread.json", {"tracks": tracks, "mean_iqr": mean})
    print(mean)


if __name__ == "__main__":
    run()
