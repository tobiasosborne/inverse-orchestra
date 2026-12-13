"""Private, disjoint SATB exercises with and without instrumental accompaniment."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfilt

from experiments.cantabile.play import DEFAULT, DIGEST
from experiments.cantabile.voice import VOWELS, Voice
from experiments.choir_read import ROLES
from experiments.provenance import begin_run, verify_run
from experiments.singing import FPS, FRAMES, RATE, SAMPLES

from .duet_data import dump
from .singing_data import DATA, SINGERS, VOICES, Stem, hall, level, target

BASE = Path("runs/choir-read")
DATASETS = BASE / "audio"
BEDS = {
    "train": ("albinoni_oboe_adagio", "glazunov_cello_menestrel", "mendelssohn_nocturne"),
    "dev": ("mussorgsky_cum_mortuis", "mussorgsky_old_castle"),
    "test": ("borodin_steppes", "saint_saens_violin_intro"),
}
SEEDS = {"train": 9201, "dev": 23002, "test": 84804}
TRAIN = 2048


def bed(k):
    return DATA / "negatives" / (k + ".ogg")


def takes(split):
    with (DATA / "vocadito/vocadito_metadata.csv").open() as f:
        return [
            Stem("vocadito", "vocadito_" + r["track_id"], r["singer_id"])
            for r in csv.DictReader(f)
            if int(r["singer_id"][1:]) in SINGERS[split]
        ]


def quartet(name):
    return [Stem("cantoria", f"Cantoria_{name}_{role}", role) for role in ROLES]


@lru_cache(maxsize=12)
def wave(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return soxr.resample(x.mean(1), sr, RATE)


def cut(path, speed, fraction):
    source = wave(path)
    count = round(SAMPLES * speed)
    start = round(fraction * max(0, len(source) - count))
    x = source[start : start + count]
    if speed != 1:
        x = soxr.resample(x, RATE * speed, RATE)
    return np.pad(x[:SAMPLES], (0, max(0, SAMPLES - len(x)))), start / RATE


def stagger(x, rng):
    """Several distant arrivals with gently varying individual phase."""
    y = x.astype(float)
    frames = np.arange(len(x))
    size = int(rng.integers(2, 7))
    for _ in range(size):
        delay = rng.uniform(0.005, 0.043)
        wander = np.interp(frames, np.linspace(0, len(x), 72), rng.normal(size=72))
        warp = (
            delay
            + 0.0012 * wander
            + 0.0007 * np.sin(frames * (2 * np.pi * rng.uniform(4.5, 6.6) / RATE))
        )
        y += rng.uniform(0.55, 0.95) * np.interp(frames - RATE * warp, frames, x, left=0, right=0)
    return y / np.sqrt(1 + 0.56 * size)


@lru_cache(maxsize=1)
def instrument():
    return Voice(DEFAULT, DIGEST)


def exercise(seed):
    """A new sustained syllable progression with independently breathing members."""
    rng = np.random.default_rng(seed)
    y = np.zeros((4, SAMPLES), float)
    truth = np.zeros((4, FRAMES), np.float32)
    count = int(rng.integers(3, 10))
    beats = np.linspace(rng.uniform(0, 0.6), rng.uniform(7.5, 8), count + 1)
    chords = rng.choice([0, 2, 4, 5, 7, 9], count) + rng.integers(0, 12)
    prev = np.array([72, 64, 56, 47]) + rng.integers(-4, 5)
    members = int(rng.integers(2, 6))
    for j, key in enumerate(chords):
        if rng.random() < 0.12:
            continue
        pcs = (key + np.array([0, rng.choice([3, 4]), 7])) % 12
        shift = rng.uniform(-0.2, 0.2)
        vowel = rng.choice(list(VOWELS))
        for k, r in enumerate(ROLES):
            pitches = np.arange((60, 52, 43, 36)[k], (83, 75, 68, 61)[k])
            candidates = pitches[np.isin(pitches % 12, pcs)]
            energy = np.abs(candidates - prev[k]) + rng.exponential(3, len(candidates))
            pitch = int(candidates[energy.argmin()])
            prev[k] = pitch
            if rng.random() < 0.10:
                continue
            start = beats[j] + rng.uniform(0, 0.06)
            end = beats[j + 1] - rng.uniform(0.01, 0.12)
            truth[k, round(start * FPS) : round(end * FPS)] = pitch
            velocity = rng.uniform(45, 105)
            for _ in range(members):
                a = max(0, round(RATE * (start + rng.normal() * 0.015)))
                b = min(SAMPLES, round(RATE * (end + rng.normal() * 0.024)))
                t = np.arange(b - a) / RATE
                db = instrument().spectrum(r, pitch, vowel, velocity, shift=rng.uniform(-1.6, 1.6))
                f0 = 440 * 2 ** ((pitch - 69) / 12)
                h = np.arange(1, min(85, int(7250 / f0)) + 1)
                amp = 10 ** (db[: len(h)] / 20)
                spec = np.r_[0, amp * np.exp(2j * np.pi * rng.random(len(h)))]
                table = np.fft.irfft(spec, n=512)
                table /= max(1e-10, np.std(table))
                cents = (
                    shift
                    + 0.11 * rng.normal()
                    + rng.uniform(0.12, 0.55)
                    * np.sin(2 * np.pi * (t * rng.uniform(4.5, 6.7) + rng.random()))
                )
                phase = (np.cumsum(f0 * np.exp2(cents / 12)) / RATE % 1) * 512
                sound = np.interp(phase, np.arange(513), np.r_[table, table[0]])
                envelope = np.minimum(1, np.minimum(t / 0.058, t[::-1] / 0.072))
                y[k, a:b] += sound * envelope * rng.uniform(0.6, 1)
    return y / np.sqrt(members), truth


def schedule(split):
    rng = np.random.default_rng(SEEDS[split])
    singers = takes(split)
    beds = BEDS[split]
    rows = []

    def add(kind, group, stems, frac, bg, bed_fraction, speed, db, crowd, seed):
        rows.append(
            {
                "kind": kind,
                "group": group,
                "stems": [vars(s) if s else None for s in stems],
                "fraction": float(frac),
                "bed": str(bg),
                "bed_fraction": float(bed_fraction),
                "speed": float(speed),
                "db": db,
                "crowd": bool(crowd),
                "seed": int(seed),
            }
        )

    if split == "train":
        durations = np.array([sf.info(quartet(w)[0].wave).duration for w in VOICES[split]])
        for _ in range(TRAIN):
            u = rng.random()
            name = rng.choice(VOICES[split], p=np.sqrt(durations) / np.sqrt(durations).sum())
            stems = [None] * 4
            kind = "train"
            if u < 0.58:
                stems = quartet(name)
                for k in rng.choice(
                    4, size=rng.choice([0, 1, 2, 3], p=[0.62, 0.17, 0.13, 0.08]), replace=False
                ):
                    stems[k] = None
            elif u < 0.74:
                kind = "generated"
            elif u < 0.83:
                # The melody anchor is chosen from the training contour only.
                s = rng.choice(singers)
                c = np.loadtxt(s.curve, delimiter=",")
                hz = c[c[:, 1] > 0, 1]
                midi = 69 + 12 * np.log2(np.median(hz) / 440)
                stems[np.argmin(abs(midi - np.array([70, 63, 56, 49])))] = s
            else:
                kind = "orchestra"
            db = None if u < 0.83 and rng.random() < 0.1 else float(rng.uniform(-12, 6))
            add(
                kind,
                name,
                stems,
                rng.random(),
                rng.choice(beds),
                rng.random(),
                2 ** (rng.uniform(-3.1, 3.1) / 12),
                db,
                rng.random() < 0.6,
                rng.integers(2**30),
            )
    else:
        for name in VOICES[split]:
            group = quartet(name)
            n = min(12, int(sf.info(group[0].wave).duration // 8))
            for j in range(n):
                bg = rng.choice(beds)
                f = rng.random()
                seed = rng.integers(2**30)
                for case, db, spread in (
                    ("unaccompanied", None, False),
                    ("equal", 0, False),
                    ("quiet", -6, False),
                    ("crowd", 0, True),
                ):
                    add(case, name, group, j / max(n - 1, 1), bg, f, 1.0, db, spread, seed)
        for j in range(24):
            ids = rng.choice(len(singers), 4, replace=False)
            while len({singers[i].singer for i in ids}) < 4:
                ids = rng.choice(len(singers), 4, replace=False)
            add(
                "independent",
                str(j),
                [singers[i] for i in ids],
                rng.random(),
                rng.choice(beds),
                rng.random(),
                1.0,
                0,
                False,
                rng.integers(2**30),
            )
        for bg in beds:
            n = min(28, int(sf.info(bed(bg)).duration // 8))
            for j in range(n):
                add(
                    "orchestra",
                    bg,
                    [None] * 4,
                    0,
                    bg,
                    j / max(1, n - 1),
                    1.0,
                    0,
                    False,
                    rng.integers(2**30),
                )
    return rows


def labels(row):
    if row["kind"] == "generated":
        return exercise(row["seed"])[1]
    result = np.zeros((4, FRAMES), np.float32)
    for i, stem in enumerate(row["stems"]):
        if stem:
            p = target({"voice": stem, "start": row["starts"][i], "speed": row["speed"]})
            p[(p > 0) & ((p < 34) | (p > 88))] = -1
            result[i] = p
    return result


def produce(job):
    split, row = job
    rng = np.random.default_rng(row["seed"])
    accompaniment, _ = cut(bed(row["bed"]), 1.0, row["bed_fraction"])
    starts = []
    original = []
    if row["kind"] == "generated":
        sources, truth = exercise(row["seed"])
        original = list(sources)
    else:
        for stem in row["stems"]:
            if stem:
                x, start = cut(Stem(**stem).wave, row["speed"], row["fraction"])
                original.append(x)
            else:
                start = 0.0
                original.append(np.zeros(SAMPLES, np.float32))
            starts.append(start)
    row["starts"] = starts
    if row["kind"] != "generated":
        truth = labels(row) if split != "test" else None
    y = np.zeros(SAMPLES, float)
    if row["kind"] != "orchestra":
        strengths = np.array([level(x) for x in original])
        for x, s in zip(original, strengths, strict=True):
            if s <= 1e-6:
                continue
            if row["crowd"] and row["kind"] != "generated":
                x = stagger(x, rng)
            gain = 10 ** (rng.uniform(-4, 4) / 20) if split == "train" else 1.0
            y += x * gain / max(s, 0.2 * max(strengths))
        if row["kind"] not in ("unaccompanied", "equal", "quiet"):
            y = hall(y, rng)
        y /= level(y)
    if row["db"] is not None:
        y = y * 10 ** (row["db"] / 20) + accompaniment / level(accompaniment)
    if split == "train":
        y = sosfilt(butter(1, rng.uniform(3200, 7600), fs=RATE, output="sos"), y)
        y += rng.normal(size=len(y)) * rng.uniform(0.0001, 0.011)
    x = (y / max(1e-7, np.max(abs(y)))).astype(np.float32)
    return row, x, truth


def build(split, dest, workers):
    rows = schedule(split)
    waves = dest / "waves.npy"
    work = dest / "cases.json"
    files = [work, waves]
    notes = dest / "labels.npy"
    stems = [*takes(split), *[s for name in VOICES[split] for s in quartet(name)]]
    paths = [
        Path("scripts/choir_read_data.py"),
        Path("scripts/singing_data.py"),
        Path("scripts/duet_data.py"),
        Path("experiments/singing/__init__.py"),
        Path("experiments/choir_read/__init__.py"),
        Path("experiments/provenance/__init__.py"),
        DATA / "vocadito/vocadito_metadata.csv",
        *[s.wave for s in stems],
        *[bed(k) for k in BEDS[split]],
    ]
    if split != "test":
        files.append(notes)
        paths.extend(s.curve for s in stems)
    if split == "train":
        paths.extend(
            [DEFAULT, Path("experiments/cantabile/voice.py"), Path("experiments/cantabile/play.py")]
        )
    stamp = begin_run(
        Path.cwd(),
        dest,
        inputs=paths,
        outputs=files,
        settings={
            "split": split,
            "seed": SEEDS[split],
            "rows": len(rows),
            "singers": sorted(SINGERS[split]),
            "works": VOICES[split],
            "beds": BEDS[split],
        },
    )
    data = np.lib.format.open_memmap(waves, mode="w+", dtype=np.float32, shape=(len(rows), SAMPLES))
    if split != "test":
        targets = np.zeros((len(rows), 4, FRAMES), np.float32)
    with ProcessPoolExecutor(workers) as pool:
        for i, (r, x, y) in enumerate(
            pool.map(produce, [(split, row) for row in rows], chunksize=2)
        ):
            rows[i] = r
            data[i] = x
            if split != "test":
                targets[i] = y
            if i % 256 == 255:
                print(split, i + 1, flush=True)
    del data
    dump(work, rows)
    if split != "test":
        np.save(notes, targets, allow_pickle=False)
    h = stamp.seal()
    verify_run(Path.cwd(), dest, h)
    print(split, h, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SEEDS)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    build(args.split, args.dest or DATASETS / args.split, args.workers)
