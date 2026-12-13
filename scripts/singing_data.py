"""Combine independently recorded voices and real instrumental passages for local research."""

import argparse
import csv
import hashlib
import subprocess
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, fftconvolve, sosfilt

from experiments.provenance import begin_run, verify_run
from experiments.singing import FPS, FRAMES, RATE, SAMPLES

from .duet_data import dump
from .sections_audio import bsed

DATA = Path("runs/voice/data")
HOME = Path("runs/singing")
ARCHIVES = {
    "cantoria": ("5878677", "CantoriaDataset_v1.0.0.zip", "16dd44822ebb4aa487d3f9de7727235a"),
    "vocadito": ("5578807", "vocadito.zip", "dea40fd18f14d899643c4ba221b33a46"),
}
VOICES = {
    "train": ("CEA", "EJB1", "EJB2", "HCB", "LBM1", "LBM2", "LJT1", "LJT2"),
    "dev": ("LNG", "RRC"),
    "test": ("SSS", "THM", "VBP", "YSM"),
}
SINGERS = {"train": set(range(1, 16)), "dev": {16, 17, 18, 19, 21}, "test": {20, *range(22, 30)}}
BEDS = {"train": slice(0, 40), "dev": slice(40, 48), "test": slice(48, 80)}


def acquire():
    """Extract waveform, F0 and singer identifiers only, without lyrics."""
    for name, (record, filename, digest) in ARCHIVES.items():
        dest = DATA / name
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            archive = Path(tmp) / filename
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--retry",
                    "4",
                    "-o",
                    str(archive),
                    f"https://zenodo.org/records/{record}/files/{filename}?download=1",
                ],
                check=True,
            )
            with archive.open("rb") as f:
                if hashlib.file_digest(f, "md5").hexdigest() != digest:
                    raise ValueError(f"Different {name} release")
            folder = Path(tmp) / name
            with zipfile.ZipFile(archive) as z:
                for file in z.namelist():
                    parts = Path(file).parts
                    if not parts or "__MACOSX" in parts or ".." in parts or file.endswith("/"):
                        continue
                    sub = None
                    if "Audio" in parts and file.lower().endswith(".wav"):
                        sub = Path("Audio") / parts[-1]
                    elif "F0_crepe" in parts and file.endswith(".csv"):
                        sub = Path("F0_crepe") / parts[-1]
                    elif "F0" in parts and file.endswith("_f0.csv"):
                        sub = Path("Annotations/F0") / parts[-1]
                    elif parts[-1] == "vocadito_metadata.csv":
                        sub = Path(parts[-1])
                    if sub is not None:
                        (folder / sub).parent.mkdir(parents=True, exist_ok=True)
                        with (folder / sub).open("xb") as f:
                            f.write(z.read(file))
            folder.rename(dest)


@dataclass(frozen=True)
class Stem:
    corpus: str
    name: str
    singer: str

    @property
    def wave(self):
        return DATA / self.corpus / "Audio" / (self.name + ".wav")

    @property
    def curve(self):
        if self.corpus == "cantoria":
            return DATA / self.corpus / "F0_crepe" / (self.name + ".csv")
        return DATA / self.corpus / "Annotations/F0" / (self.name + "_f0.csv")


def stems(which):
    voices = "A" if which == "test" else "STB"
    for work in VOICES[which]:
        for tag in voices:
            yield Stem("cantoria", f"Cantoria_{work}_{tag}", "Cantoria-" + tag)
    with (DATA / "vocadito/vocadito_metadata.csv").open() as f:
        for row in csv.DictReader(f):
            if int(row["singer_id"][1:]) in SINGERS[which]:
                yield Stem("vocadito", "vocadito_" + row["track_id"], row["singer_id"])


@lru_cache(maxsize=12)
def samples(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return soxr.resample(x.mean(1), sr, RATE)


def cut(path, fraction, speed=1.0):
    x = samples(path)
    length = round(SAMPLES * speed)
    start = round(fraction * max(0, len(x) - length))
    y = x[start : start + length]
    if speed != 1.0:
        y = soxr.resample(y, RATE * speed, RATE)
    return np.pad(y[:SAMPLES], (0, max(0, SAMPLES - len(y)))), start / RATE


@lru_cache(maxsize=6)
def contour(path):
    return np.loadtxt(path, delimiter=",", ndmin=2)


def target(row):
    """The released Cantoría labels are estimates. Reject uncertain transitions."""
    if row["voice"] is None:
        return np.zeros(FRAMES, np.float32)
    stem = Stem(**row["voice"])
    f = contour(stem.curve)
    q = row["start"] + np.arange(FRAMES) / FPS * row["speed"]
    k = np.clip(np.searchsorted(f[:, 0], q), 1, len(f) - 1)
    k -= np.abs(f[k - 1, 0] - q) < np.abs(f[k, 0] - q)
    freq = f[k, 1] * row["speed"]
    voiced = freq > 0
    pitch = np.where(voiced, 69 + 12 * np.log2(np.maximum(1, freq) / 440), 0.0)
    if stem.corpus == "cantoria":
        confidence = f[k, 2]
        pitch = np.where(confidence < 0.20, 0.0, np.where(confidence >= 0.60, pitch, -1.0))
    pitch[q > f[-1, 0]] = 0.0
    return pitch.astype(np.float32)


def level(x):
    rms = np.sqrt(np.mean(np.reshape(x, (-1, RATE // 20)) ** 2, 1))
    return max(1.0e-6, float(np.quantile(rms, 0.85)), float(rms.max()) * 0.15)


def hall(x, rng):
    length = int(RATE * rng.uniform(0.25, 1.9))
    return_gain = rng.uniform(0.06, 0.68)
    impulse = rng.normal(size=length) * np.exp(np.linspace(0, -6.9, length))
    impulse = sosfilt(butter(1, rng.uniform(1200, 6500), fs=RATE, output="sos"), impulse)
    impulse[: round(0.015 * RATE)] = 0
    impulse *= return_gain / max(1.0e-6, np.linalg.norm(impulse))
    impulse[0] = 1
    return fftconvolve(x, impulse)[: len(x)]


def examples(which):
    training = which == "train"
    backgrounds = bsed()[BEDS[which]]
    random = np.random.default_rng({"train": 141, "dev": 721, "test": 893}[which])
    # Uniformly interleave different conductors. Use the same bed for all level controls.
    for stem in stems(which):
        count = 24 if training else (5 if stem.corpus == "cantoria" else 2)
        for i in range(count):
            frac = random.random() if training else (i + 0.5) / count
            speed = 2 ** (random.uniform(-1.6, 1.6) / 12.0) if training else 1.0
            x, start = cut(stem.wave, frac, speed)
            x = hall(x, random)
            bed = backgrounds[random.integers(len(backgrounds))]
            y, _ = cut(bed, random.random())
            x /= level(x)
            y = y / level(y)
            gains = [random.uniform(-10, 6)] if training else [-6.0, 0.0, None]
            for gain in gains:
                mixture = x if gain is None else y + x * 10 ** (gain / 20.0)
                yield (
                    mixture,
                    {
                        "voice": vars(stem),
                        "start": start,
                        "speed": speed,
                        "bed": bed.name,
                        "gain": gain,
                    },
                )
    for path in backgrounds:
        for _ in range(6 if training else 1):
            y, start = cut(path, random.random())
            yield y, {"voice": None, "start": start, "bed": path.name, "gain": None}


def identity(signal, existing):
    """Keep distinct scheduled trials even when a resting voice adds exact silence."""
    digest = hashlib.sha256(signal.tobytes()).hexdigest()
    key = digest
    occurrence = 0
    while key in existing:
        occurrence += 1
        key = hashlib.sha256(f"{digest}:{occurrence}".encode()).hexdigest()
    return key, digest


def build(which, dest):
    if which not in ("train", "dev", "test"):
        raise ValueError("Unknown corpus")
    inputs = [
        *bsed()[BEDS[which]],
        Path(__file__),
        "experiments/singing/__init__.py",
        DATA / "vocadito/vocadito_metadata.csv",
        "scripts/sections_audio.py",
        "benchmarks/singing.md",
    ]
    inputs.extend(s.wave for s in stems(which))
    if which != "test":
        inputs.extend(s.curve for s in stems(which))
    folder = dest / "audio"
    record = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "study.json"],
        output_dirs=[folder],
        settings={
            "split": which,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    folder.mkdir()
    info = {}
    for i, (signal, metadata) in enumerate(examples(which)):
        x = (signal / max(1.0e-7, abs(signal).max()) * 0.78).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite waveform")
        h, digest = identity(x, info)
        info[h] = metadata | {"signal_sha256": digest}
        values = {"audio": x}
        if which != "test":
            values["label"] = target(metadata)
        with (folder / (h + ".npz")).open("xb") as file:
            np.savez(file, **values)
        if i % 100 == 0:
            print(which, i, flush=True)
    dump(dest / "study.json", info)
    seal = record.seal()
    verify_run(Path.cwd(), dest, seal)
    print(which, len(info), seal, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("sources", "train", "dev", "test"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.stage == "sources":
        acquire()
    else:
        build(args.stage, args.out or HOME / args.stage)
