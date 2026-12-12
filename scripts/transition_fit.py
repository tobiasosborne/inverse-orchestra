"""Fit local, two-sided note changes and freeze transferable measurements."""

import json

import numpy as np
import soundfile as sf

from experiments.bow.analysis import RATE
from experiments.bow.transitions import examples, fit

from .bow_phrase import OUT
from .duet_data import DEV, GRADING, dump, sha, split
from .duet_reference import violin

RESULT = OUT / "transitions"
BANK = RESULT / "transitions.npz"


def ids(role):
    return [f"{i:02d}" for i in range(1, 21) if split(i) == role]


def notes(key):
    folder = GRADING if split(int(key)) == "test" else DEV
    return np.array(sorted(violin(folder / (key + "_notes_VN.csv"))))[:, :3]


def main():
    report = {}
    groups = []
    for key in ids("train"):
        path = DEV / (key + "_VN_dry.wav")
        audio, r = sf.read(path)
        if r != RATE or audio.ndim != 1:
            raise ValueError("Invalid training audio")
        group = examples(audio, notes(key))
        report[key] = {
            "count": len(group[0]),
            "audio": sha(path),
            "labels": sha(DEV / (key + "_notes_VN.csv")),
        }
        groups.append(group)
    model = fit(groups)
    RESULT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(BANK, **model)
    print("Pairs", len(model["context"]), "tracks", len(groups), "bank", sha(BANK))
    dump(RESULT / "fit.json", {"tracks": report, "bank": sha(BANK), "count": len(model["context"])})


def load():
    if sha(BANK) != json.loads((RESULT / "fit.json").read_text())["bank"]:
        raise ValueError("Transition bank changed")
    with np.load(BANK) as f:
        return dict(f)


if __name__ == "__main__":
    main()
