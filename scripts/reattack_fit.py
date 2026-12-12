"""Fit release and reattack classifiers on the eight designated duet training IDs."""

from pathlib import Path

import joblib
import numpy as np

from experiments.duet.fusion import Player, decode
from experiments.reattack import attack, listen, release

from .duet_candidates import CANDIDATES, data, sources
from .duet_data import AUDIO, CACHE, DEV, dump, rows, sha
from .duet_energy import ENERGY
from .duet_fit import targets
from .duet_listen import SPLIT
from .duet_metrics import pair
from .duet_reference import reference

ROOT = Path("runs/reattack")
MODEL = ROOT / "model.joblib"


def folds(records):
    """Leave a pair of performances out, along with every mix of each."""
    ids = sorted({r["id"] for r in records})
    for start in range(0, len(ids), 2):
        test = set(ids[start : start + 2])
        yield ([r for r in records if r["id"] not in test], [r for r in records if r["id"] in test])


def crossfit(records):
    """Generate training events with the evaluated pieces absent from Player.fit."""
    predictions = {}
    for training, held in folds(records):
        x, y = [], []
        for record in training:
            sample = data(record["sha256"])
            x.append(sample["x"])
            y.append(targets(sample["candidates"], reference(DEV, record["id"])))
        x = np.vstack(x)
        models = [Player.fit(x, v) for v in np.concatenate(y, axis=1)]
        for record in held:
            key = record["sha256"]
            sample = data(key)
            stats = [m.estimate(sample["x"]) for m in models]
            predictions[key] = decode(sample["candidates"], stats)
        print("Held out", sorted({r["id"] for r in held}), flush=True)
    return predictions


def endings(notes, truth, activity, levels):
    h, geom, full = release.features(notes, activity, levels)
    i, j = pair(truth, notes).T
    error = notes[j, 0, None] + h[j] - truth[i, 1, None]
    allowed = np.maximum(0.05, (truth[i, 1, None] - truth[i, 0, None]) * 0.20)
    keep = (j[:, None] * h.shape[1] + np.arange(h.shape[1])).ravel()
    return geom[keep], full[keep], (abs(error) <= allowed + 1e-8).ravel()


def fit_release(samples):
    geom, full, y = zip(*samples, strict=True)
    labels = np.concatenate(y)
    return [release.fit(np.vstack(x), labels) for x in (geom, full)]


def attack_labels(frames, pitches, target):
    nearest = attack.local(frames / listen.FPS, pitches, target)
    return np.minimum(nearest[:, 0], nearest[:, 2]) < 0.041


def solo(record):
    return DEV / f"{record['id']}_VN_{record['room']}.wav"


def windows(record, events, truth, split):
    """Learn from the isolated violin and the raw mix at identical pitch-times."""
    frames, pitches = attack.lattice(events, split)
    novel = attack.disputed(frames, pitches, events)
    matches = pair(truth, events[events[:, 3] == 1])
    missing = np.delete(truth, matches[:, 0], axis=0)
    item = {
        "events": events,
        "frames": frames[novel],
        "pitches": pitches[novel],
        "novel": novel,
        "annotations": attack_labels(frames, pitches, truth),
        "missed": attack_labels(frames[novel], pitches[novel], missing),
    }
    for name, path in (("mix", AUDIO / (record["sha256"] + ".wav")), ("solo", solo(record))):
        item[name] = listen.features(listen.spectrum(listen.audio(path)), frames, pitches)
    return item


def specialists(items):
    labels = np.concatenate([item["annotations"] for item in items])
    keep = labels | (np.random.default_rng(8149).random(len(labels)) < 0.32)
    return [
        attack.classifier(np.vstack([d[k] for d in items])[keep], labels[keep])
        for k in ("mix", "solo")
    ]


def fit_attack(records, items):
    """Cross-fit each spectral opinion. The second stage only hears mixtures."""
    matrices, labels = [], []
    for training, held in folds(records):
        models = specialists([items[r["sha256"]] for r in training])
        for record in held:
            key = record["sha256"]
            item = items[key]
            _, split, energy = sources(key)
            x, _ = attack.design(
                item["frames"],
                item["pitches"],
                item["events"],
                split,
                energy["levels"],
                item["mix"][item["novel"]],
                models,
            )
            matrices.append(x)
            labels.append(item["missed"])
    x, y = np.vstack(matrices), np.concatenate(labels)
    return {
        "specialists": specialists(list(items.values())),
        "mix": attack.classifier(x[:, :-5], y),
        "attack": attack.classifier(x, y),
    }


def manifest(records):
    paths = set()
    for r in records:
        key = r["sha256"]
        wav = AUDIO / (key + ".wav")
        if sha(wav) != key:
            raise ValueError("Changed mixture")
        paths.update([wav, solo(r), DEV / (r["id"] + "_PF.mid"), DEV / (r["id"] + "_notes_VN.csv")])
        paths.update(d / (key + ".npz") for d in (CACHE, CANDIDATES, SPLIT, ENERGY))
    return {str(p): sha(p) for p in paths}


def fit():
    if MODEL.exists() or MODEL.with_suffix(".json").exists():
        raise FileExistsError("Preserving the trained model")
    records = rows("train")
    inputs = manifest(records)
    events = crossfit(records)
    samples = [[], []]
    items = {}
    for r in records:
        key = r["sha256"]
        notes = events[key]
        truth = reference(DEV, r["id"])
        _, split, energy = sources(key)
        for k, name in enumerate(("pf_maps", "vn_maps")):
            samples[k].append(
                endings(
                    notes[notes[:, 3] == k],
                    truth[truth[:, 3] == k],
                    split[name],
                    energy["levels"][k],
                )
            )
        items[key] = windows(r, notes, truth[truth[:, 3] == 1], split)
    models = {"release": [fit_release(seq) for seq in samples]}
    print("Release classifiers fitted", flush=True)
    models.update(fit_attack(records, items))
    if inputs != manifest(records):
        raise ValueError("Training data changed")
    ROOT.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, MODEL, compress=3)
    dump(
        MODEL.with_suffix(".json"),
        {
            "files": inputs,
            "sha256": sha(MODEL),
            "train": [r["sha256"] for r in records],
            "script": sha(Path(__file__)),
        },
    )
    print("Model", sha(MODEL), flush=True)


if __name__ == "__main__":
    fit()
