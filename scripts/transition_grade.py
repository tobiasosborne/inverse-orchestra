"""Measure listener-independent changes around the note boundary on frozen renderings."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from experiments.bow.analysis import RATE
from experiments.bow.transitions import INNER, eligible, measure

from .bow_phrase import ROOT
from .duet_data import directory, dump, member, sha
from .transition_fit import RESULT, ids, notes
from .transition_predict import ARMS, TEST_AUDIO, verify


def targets(role):
    verify(role)
    if role == "test":
        depot = directory()

        def get(key):
            name = key + "_VN_dry.wav"
            return member(depot["KRAISLER/performance_wav/" + name], TEST_AUDIO / name)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(get, ids(role)))
        return TEST_AUDIO
    return ROOT / "validation"


def subset(truth, predicted, selector, steps):
    if not selector.any():
        return None
    target = truth[selector]
    metrics = {}
    for k in ARMS:
        sample = predicted[k][selector]
        error = abs(sample - target)[:, :, INNER].mean(axis=(0, 2))
        change = steps[selector] != 0
        progress = (
            abs(sample[change, 2][:, INNER] - target[change, 2][:, INNER]).mean()
            if change.any()
            else None
        )
        metrics[k] = {
            "level_mae": error[0],
            "color_mae": error[1],
            "handoff_mae": progress,
            "center_db": float(np.median(sample[:, 0, sample.shape[2] // 2])),
        }
    return {
        "count": len(target),
        "target_db": float(np.median(target[:, 0, target.shape[2] // 2])),
        "scores": metrics,
    }


def paired(old, new):
    delta = np.subtract(old, new)
    replicates = np.random.default_rng(349).choice(delta, (20000, len(delta))).mean(axis=1)
    return {
        "reduction": delta.mean(),
        "interval": np.quantile(replicates, [0.025, 0.975]).tolist(),
        "wins": int(sum(delta > 0)),
        "ties": int(sum(delta == 0)),
        "losses": int(sum(delta < 0)),
    }


def grade(role):
    source = targets(role)
    out = RESULT / role
    tracks = {}
    for key in ids(role):
        path = source / (key + "_VN_dry.wav")
        x, r = sf.read(path)
        score = notes(key)
        with np.load(out / (key + ".npz")) as f:
            j = f["index"]
            if r != RATE or not np.array_equal(j, eligible(score)):
                raise ValueError("Invalid reference or changed inclusion")
            steps = score[j, 2] - score[j - 1, 2]
            truth = measure(x, score[j, 0])
            tracks[key] = {
                "audio": sha(path),
                "all": subset(truth, f, j >= 0, steps),
                "change": subset(truth, f, steps != 0, steps),
                "repeat": subset(truth, f, steps == 0, steps),
            }
    results = {}
    for kind in ("all", "change", "repeat"):
        group = [r[kind] for r in tracks.values() if r[kind] is not None]
        if not group:
            continue

        def values(arm, metric, records=group):
            return [
                r["scores"][arm][metric] for r in records if r["scores"][arm][metric] is not None
            ]

        means = {
            k: {
                m: float(np.mean(values(k, m)))
                for m in ("level_mae", "color_mae", "handoff_mae")
                if values(k, m)
            }
            for k in ARMS
        }
        diff = {
            k: paired(values(k, "level_mae"), values("context", "level_mae"))
            for k in ("original", "common")
        }
        results[kind] = {
            "count": sum(r["count"] for r in group),
            "tracks": len(group),
            "mean": means,
            "differences": diff,
        }
        print(kind, results[kind]["count"], means, diff, flush=True)
    report = {"tracks": tracks, "aggregate": results, "seal": sha(out / "seal.json")}
    dump(out / "results.json", report)
    print("Results", sha(out / "results.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("dev", "test"))
    grade(parser.parse_args().role)
