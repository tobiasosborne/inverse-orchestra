"""Audit proposed new piano attacks on a synthetic miniature and real KRAISLER mixtures."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import soundfile as sf
import torch

from experiments.hammer.evidence import demodulate, pitches
from experiments.hammer.network import note_array
from experiments.phrase.performance import ARMS

from .bow_play import BANK
from .duet_data import AUDIO, GRADING, dump, rows, sha
from .duet_metrics import pair, summary
from .duet_reference import piano
from .duet_round import folder, verify
from .hammer_data import OUT
from .hammer_fit import METHODS
from .hammer_test import infer, load
from .phrase_play import DEST
from .phrase_roundtrip import HERE, SCORE, seal

PANEL = OUT / "transfer"


@lru_cache(maxsize=1)
def setup():
    torch.set_num_threads(1)
    with np.load(BANK) as f:
        hz = pitches(dict(f))
    return hz, load()


def propose(wav):
    hz, models = setup()
    x, rate = sf.read(wav, always_2d=True)
    z = demodulate(x.mean(1), rate, hz)
    return infer(z, models)


def predict(wav):
    key = sha(wav)
    path = PANEL / (key + ".npz")
    if not path.exists():
        np.savez_compressed(path, **propose(wav))
    return sha(path)


def extra(piano_notes, hits):
    """Only add a previously absent key. A simultaneous violin can mask a unison."""
    candidates = note_array(hits)
    if not len(piano_notes):
        return candidates
    matched = (abs(candidates[:, 0, None] - piano_notes[:, 0]) <= 0.1) & (
        candidates[:, 2, None] == piano_notes[:, 2]
    )
    return candidates[~matched.any(1)]


def compare(truth, native, key):
    def metric(events):
        return summary(len(pair(truth, events)), len(events), len(truth))

    piano_notes = native[native[:, 3] == 0]
    table = {"native": metric(piano_notes)}
    with np.load(PANEL / (key + ".npz")) as z:
        for method in METHODS:
            table[method] = metric(note_array(z[method]))
            combined = np.vstack([piano_notes, extra(piano_notes, z[method])])
            table[method + "+native"] = metric(combined)
    return table


def main():
    verify("test")
    source = seal()
    waves = [AUDIO / (r["sha256"] + ".wav") for r in rows("test")]
    waves.extend(DEST / (k + ".wav") for k in ARMS)
    PANEL.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        files = dict(zip([sha(w) for w in waves], pool.map(predict, waves), strict=True))
    names = json.loads((SCORE / "night-ferry.json").read_text())["events"]
    truth = np.array(
        [[n["start"], n["start"] + n["hold"], n["pitch"], 0] for n in names if n["part"]]
    )
    synthetic = {}
    for k in ARMS:
        key = sha(DEST / (k + ".wav"))
        with np.load(HERE / "native" / k / "events.npz") as f:
            synthetic[k] = compare(truth, f["notation"], key)
        print(
            k,
            {m: (v["correct"], v["estimated"], round(v["f1"], 4)) for m, v in synthetic[k].items()},
        )
    real = {}
    for r in rows("test"):
        key = r["sha256"]
        with np.load(folder("test") / "predictions" / (key + ".npz")) as z:
            notes = z["grouped"]
        truth = np.array(piano(GRADING / (r["id"] + "_PF.mid")))
        real[key] = compare(truth, notes, key)
    for name in synthetic["phrase"]:
        print(
            name,
            np.mean([r[name]["f1"] for r in real.values()]),
            sum(r[name]["correct"] for r in real.values()),
            sum(r[name]["estimated"] for r in real.values()),
        )
    dump(
        PANEL / "results.json",
        {
            "status": "development",
            "models": sha(OUT / "freeze.json"),
            "source": source,
            "predictions": files,
            "night_ferry": synthetic,
            "real": real,
        },
    )


if __name__ == "__main__":
    main()
