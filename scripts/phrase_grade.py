"""Measure distributions of performed boundary levels after the Bach predictions are sealed."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.bow.transitions import INNER, TIMES, eligible
from experiments.phrase.dynamics import continuous, crps
from experiments.phrase.performance import ARMS, DRAWS, level_curves

from .phrase_data import AUDIO, HORIZON, IDS, SR, WORKS, events, get, sha, write
from .phrase_predict import ROUND, verify

MID = len(TIMES) // 2


def spread(levels):
    return float(np.mean(np.diff(np.percentile(levels, [25, 75], axis=-1), axis=0)))


def metrics(index, predicted, truth):
    if not len(index):
        return {"joins": 0, "links": 0}
    connected = continuous(index)[1:]
    measured = spread(truth[:, MID])
    delta = np.diff(truth[:, MID])[connected]
    scores = {}
    for name in ARMS:
        sample = predicted[name]
        count = 1 if name == "context" else DRAWS
        if sample.shape != (count, *truth.shape) or not np.isfinite(sample).all():
            raise ValueError("Invalid ensemble")
        central = sample[:, :, INNER]
        actual = truth[:, INNER]
        changes = np.diff(sample[:, :, MID], axis=1)[:, connected]
        width = spread(sample[:, :, MID])
        scores[name] = {
            "crps": float(crps(central, actual).mean()),
            "mae": float(abs(central - actual).mean()),
            "iqr": width,
            "iqr_error": abs(width - measured),
            "delta_crps": float(crps(changes, delta).mean()) if len(delta) else None,
        }
    return {
        "joins": len(index),
        "links": int(connected.sum()),
        "actual_iqr": measured,
        "scores": scores,
    }


def track(key):
    path = get(key, "wav", AUDIO, span=(0, SR * HORIZON * 4 + 65536))
    wave, rate = sf.read(path, frames=SR * HORIZON)
    if rate != SR or wave.shape != (SR * HORIZON,) or not np.isfinite(wave).all():
        raise ValueError(f"Invalid mono prefix {key}")
    notes = events(key)
    valid = eligible(notes)
    valid = valid[notes[valid, 0] <= HORIZON - 0.11]
    points = np.rint(notes[valid, 0] * SR).astype(int)
    actual = level_curves(wave, points)
    with np.load(ROUND / f"{key}.npz") as f:
        np.testing.assert_array_equal(valid, f["index"])
        info = metrics(valid, f, actual)
    return {**info, "audio_prefix": sha(path)}


def summarize(rows):
    def mean(items):
        valid = [item for item in items if item is not None]
        return float(np.mean(valid)) if valid else None

    tracks = [r for r in rows if r["joins"]]
    if not tracks:
        raise ValueError("No eligible material for this work")
    return {
        "joins": sum(r["joins"] for r in tracks),
        "links": sum(r["links"] for r in tracks),
        "actual_iqr": mean([r["actual_iqr"] for r in tracks]),
        "scores": {
            k: {m: mean([r["scores"][k][m] for r in tracks]) for m in tracks[0]["scores"][k]}
            for k in ARMS
        },
    }


def grade():
    verify()
    lock = {"seal": sha(ROUND / "seal.json"), "grader": sha(Path(__file__))}
    gate = AUDIO / "lock.json"
    if gate.exists() and json.loads(gate.read_text()) != lock:
        raise ValueError("Source changed since opening targets")
    if not gate.exists():
        write(gate, lock)
    with ThreadPoolExecutor(4) as pool:
        tracks = dict(zip(IDS, pool.map(track, IDS), strict=True))
    verify()
    works = {w: summarize([tracks[i] for i in ids]) for w, ids in WORKS.items()}
    total = summarize(works.values())
    decision = {}
    for name in ARMS[1:]:

        def improves(row, arm=name):
            return row["scores"][arm]["crps"] < row["scores"]["context"]["crps"]

        wins = sum(improves(r) for r in works.values())
        decision[name] = {"wins": wins, "passes": wins >= 2 and improves(total)}
    report = {**lock, "tracks": tracks, "works": works, "overall": total, "decision": decision}
    file = ROUND / "results.json"
    if file.exists() and json.loads(file.read_text()) != report:
        raise ValueError("Grades differ from the first report")
    if not file.exists():
        write(file, report)
    for k, r in works.items():
        print(k, r["joins"], *(round(r["scores"][n]["crps"], 4) for n in ARMS))
    print(total, decision, sha(file))


if __name__ == "__main__":
    grade()
