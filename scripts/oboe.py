"""Separate held-out timbre prediction from the ability to store a note."""

import csv
import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import binary_closing, find_objects, label

from experiments.adaptation import digest, dump
from experiments.oboe import KINDS, RATE, errors, fit, frequency, measure

from .fetch import download

URL = "https://theremin.music.uiowa.edu/sound%20files/MIS/Woodwinds/oboe/oboe.zip"
HASH = "ec68c95509d539543b2ff25e7f7137c2d0f84132aaaf8acc0b6e8cb7fa3c3d3b"
ROOT = Path("outputs/solo")
SONGS = Path("runs/candidate/01_AudioAndAnnotations")
JAN = "Jan_DuGrosserSchmerzensmann"
ANON = "Anonymous_AusMeinesHerzensGrunde"


def scales():
    archive = download(URL, "runs/solo/oboe.zip")
    if digest(archive) != HASH:
        raise ValueError("Unexpected Iowa sample archive")
    rows = []
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            _, dynamic, span, _ = name.split(".")
            d = {"pp": -1, "mf": 0, "ff": 1}[dynamic]
            lo, hi = {"Bb3B3": (58, 60), "C4B4": (60, 72), "C5B5": (72, 84), "C6Ab6": (84, 93)}[
                span
            ]
            x, r = sf.read(io.BytesIO(z.read(name)))
            if r != RATE or x.ndim != 1:
                raise ValueError("Expected 44.1 kHz mono samples")
            power = np.sqrt(np.mean(x[: len(x) // 441 * 441].reshape(-1, 441) ** 2, axis=1))
            sections = find_objects(
                label(binary_closing(power > 0.11 * power.max(), iterations=2))[0]
            )
            regions = [s for (s,) in sections if s.stop - s.start > 24]
            pitches = [p for p in range(lo, hi) if (p, d) != (61, -1)]
            for p, s in zip(pitches, regions, strict=True):
                mid = (s.start + s.stop) / 200
                a = measure(x, mid, frequency(p), (s.stop - s.start) / 100)
                if np.max(a) < 0.1:
                    raise ValueError("No harmonics")
                rows.append((p, d, *a))
    bank = np.array(rows)
    if len(set(map(tuple, bank[:, :2]))) != 104:
        raise ValueError("Incomplete scale")
    return bank


def folds(p, d):
    for k in range(12):
        yield f"class_{k}", p % 12 == k
    yield "low", p < 64
    yield "high", p >= 87
    for level, name in enumerate(("pp", "mf", "ff"), -1):
        yield name, d == level


def stats(values):
    return {
        "n": len(values),
        "db": float(np.mean(values[:, 0])),
        "energy": float(np.mean(values[:, 1])),
    }


def evaluate(bank):
    p, d = bank[:, :2].T
    a = bank[:, 2:]
    result = {}
    for kind in KINDS:
        row = result[kind] = {}
        held = []
        for name, test in folds(p, d):
            model = fit(p[~test], d[~test], a[~test], kind)
            err = errors(p[test], a[test], model.predict(p[test], d[test]))
            row[name] = stats(err)
            if name.startswith("class_"):
                held.append(err)
        row["pitch_classes"] = stats(np.vstack(held))
        all_notes = fit(p, d, a, kind)
        row["parameters"] = all_notes.weights.size
        row["training"] = stats(errors(p, a, all_notes.predict(p, d)))
    return result


def read_song(folder):
    """Performance labels give the conditioning pitch and time for this diagnostic."""
    wav = folder / "tracks_normalized/01_ob.wav"
    notes = folder / "annotations/01_ob_notes.csv"
    x, r = sf.read(wav)
    if x.ndim != 1 or r != RATE:
        raise ValueError("Expected an isolated 44.1 kHz mono track")
    rows = []
    with notes.open() as f:
        for entry in csv.DictReader(f):
            a, hz, dur = [float(entry[k]) for k in ("TIME", "VALUE", "DURATION")]
            p = round(69 + 12 * np.log2(hz / 440))
            amp = measure(x, a + dur / 2, hz, dur)
            rows.append((p, 0, *amp))
    return np.array(rows)


def signature(folder):
    root = ET.parse(folder / (folder.name + ".musicxml"))
    keys = {int(k.text) for k in root.findall("part/measure/attributes/key/fifths")}
    if len(keys) != 1:
        raise ValueError("Expected one signature")
    return keys.pop()


def players(bank):
    base = fit(bank[:, 0], bank[:, 1], bank[:, 2:])
    jan = read_song(SONGS / JAN)
    args = (jan[:, 0], jan[:, 1], jan[:, 2:])
    return {"Iowa": base, "Jan": fit(*args), "adapted": fit(*args, prior=base)}, jan


def repertoire():
    folders = sorted(
        (SONGS / "metadata_songs.csv").read_text(encoding="utf-8-sig").splitlines()[1:]
    )
    names = [line.split(";")[0] for line in folders if line and line.split(";")[0] != JAN]
    if len(set(names)) != 9:
        raise ValueError("Expected nine transfer songs")
    return {name: read_song(SONGS / name) for name in names}


def by_signature(bank, jan, data):
    """Exploratory cross-validation on complete signature groups, including Jan."""
    songs = {JAN: jan, **data}
    rows = np.vstack(list(songs.values()))
    keys = np.concatenate([np.full(len(v), signature(SONGS / k)) for k, v in songs.items()])
    output = {}
    for kind in ("smooth", "dense"):
        base = fit(bank[:, 0], bank[:, 1], bank[:, 2:], kind)
        for variant, prior in (("local", None), ("adapted", base)):
            result = output[f"{kind}_{variant}"] = {}
            pooled = []
            for key in sorted(set(keys)):
                training = rows[keys != key]
                test = rows[keys == key]
                model = fit(training[:, 0], training[:, 1], training[:, 2:], kind, prior)
                err = errors(test[:, 0], test[:, 2:], model.predict(test[:, 0], 0))
                result[str(key)] = stats(err)
                pooled.append(err)
            result["all"] = stats(np.vstack(pooled))
    return output


def transfer(models, jan, data):
    fit_key = signature(SONGS / JAN)
    test = np.vstack(list(data.values()))
    p = test[:, 0]
    keys = np.concatenate(
        [np.full(len(rows), signature(SONGS / name)) for name, rows in data.items()]
    )
    known = jan[:, 0]
    repeated = np.isin(p, known)
    outside = (p < known.min()) | (p > known.max())
    masks = {
        "all": np.ones(len(p), bool),
        "seen": repeated,
        "inside": ~repeated & ~outside,
        "outside": outside,
        "new_signature": keys != fit_key,
    }
    result = {}
    for name, model in models.items():
        err = errors(p, test[:, 2:], model.predict(p, 0))
        result[name] = {k: stats(err[v]) for k, v in masks.items()}
        result[name]["works"] = {}
        begin = 0
        for work, notes in data.items():
            result[name]["works"][work] = stats(err[begin : begin + len(notes)])
            begin += len(notes)
    return result


def main():
    bank = scales()
    report = evaluate(bank)
    dump(ROOT / "range.json", report)
    for k, r in report.items():
        print(
            k,
            r["parameters"],
            *[
                round(r[g]["db"], 3)
                for g in ("training", "pitch_classes", "low", "high", "pp", "mf", "ff")
            ],
            flush=True,
        )
    models, jan = players(bank)
    data = repertoire()
    tested = transfer(models, jan, data)
    dump(ROOT / "signatures.json", by_signature(bank, jan, data))
    dump(ROOT / "transfer.json", tested)
    for k, r in tested.items():
        print(k, [(g, v["n"], round(v["db"], 3)) for g, v in r.items() if g != "works"])
    np.savez(ROOT / "player.npz", iowa=models["Iowa"].weights, correction=models["adapted"].weights)
    # Synthesize a scale from the fitted parameters, without carrier phase or audio.
    scale = np.concatenate([models["adapted"].play(p, 0, 0.35) for p in range(58, 93)])
    sf.write(ROOT / "scale.wav", scale * 0.8 / max(abs(scale)), RATE, subtype="PCM_24")


if __name__ == "__main__":
    main()
