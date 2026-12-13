"""Access only the declared mix observation arrays and acoustic attack records."""

import json
from pathlib import Path

import numpy as np

from experiments.provenance import file_sha256
from experiments.sections.views import PRIMARY, Views
from symphony.score import Attack, Chair
from symphony.solo import line


def source(label):
    if label == "a":
        sound = Path("runs/aria/concert/performance.wav")
        views = Views(directory=Path("outputs/aria/concert/evidence"), views=(PRIMARY,))
        ledger = Path("outputs/aria/concert/reading/combined/ledger.json")
        key = file_sha256(sound)
        solo = None
    elif label == "b":
        sound = Path("data/mahler/4.mp3")
        views = Views(views=(PRIMARY,))
        ledger = Path("outputs/symphony/reassigned-v2/4/ledger.json")
        key = file_sha256(sound)
        solo = Path("outputs/aria/first/estimates") / (key + ".npz")
    else:
        raise ValueError("Unknown observation set")
    files = [sound, ledger, views.path(PRIMARY, key)]
    if solo is not None:
        files.append(solo)
    return files, (views, key, ledger, solo)


def read(views, key, ledger, solo):
    data = views.load(PRIMARY, key)
    obs = {k: data[k] for k in ("beat", "env")}
    raw = json.loads(ledger.read_bytes())["attacks"]
    notes = [Attack(**(item | {"chair": Chair(**item["chair"])})) for item in raw]
    if solo is not None:
        with np.load(solo, allow_pickle=False) as archive:
            new = line(archive["solo_notes"], obs["env"])
        notes = [e for e in notes if e.part not in (12, 13)]
        notes.extend(new)
    return obs, tuple(sorted(notes, key=lambda e: e.start))
