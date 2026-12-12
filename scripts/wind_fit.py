"""Freeze an eight-player bank using only the isolated Jan chorale calibration tracks."""

import csv
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.adaptation import digest, dump
from experiments.recording import separate
from experiments.wind import PARTS, RATE, fit_voice, together

from .fetch import download
from .oboe import JAN, SONGS
from .solo_material import DIRECTORY_HASH, SIZE, START, URL, member

TRACKS = ("01_fl", "01_ob", "02_cl", "01_as", "01_fh", "03_bs", "04_bcl", "04_tb")
DEST = Path("outputs/octet")


def material():
    root = SONGS.parent
    directory = download(URL, root / "cbdir.zip", span=(START, SIZE))
    if digest(directory) != DIRECTORY_HASH:
        raise ValueError("Unexpected archive directory")
    with zipfile.ZipFile(directory) as z:
        prefix = f"{SONGS.name}/{JAN}/"
        for label in TRACKS:
            for filename in (f"tracks_normalized/{label}.wav", f"annotations/{label}_notes.csv"):
                member(z.getinfo(prefix + filename), root)
        member(z.getinfo(f"{SONGS.name}/metadata_tracks.csv"), root)


def main():
    material()
    with (SONGS / "metadata_tracks.csv").open() as f:
        ids = {
            row["path_audio"]: row["performer"]
            for row in csv.DictReader(f, delimiter=";")
            if row["song_id"] == JAN
        }
    if len({ids[k + ".wav"] for k in TRACKS}) != len(TRACKS):
        raise ValueError("Expected distinct musicians")
    data = {}
    inputs = {}
    rows = []
    for part, label in zip(PARTS, TRACKS, strict=True):
        stem = SONGS / JAN / "tracks_normalized" / (label + ".wav")
        anno = SONGS / JAN / "annotations" / (label + "_notes.csv")
        with anno.open() as f:
            obs = np.array(
                [[float(r[k]) for k in ("TIME", "DURATION", "VALUE")] for r in csv.DictReader(f)]
            )
        x, sr = sf.read(stem)
        if sr != RATE or x.ndim != 1:
            raise ValueError("Unexpected source format")
        voice = fit_voice(separate(x, sr).performance, obs)
        rows.append(obs)
        inputs[part] = {
            "track": label,
            "audio": digest(stem),
            "measurements": digest(anno),
            "count": len(obs),
        }
        print(part, len(obs), voice["pitches"], voice["vibrato"].round(2), flush=True)
        for k, v in voice.items():
            data[part + "_" + k] = v
    data["timing"] = together(rows)
    DEST.mkdir(parents=True, exist_ok=True)
    file = DEST / "winds.npz"
    np.savez_compressed(file, **data)
    dump(
        DEST / "fit.json",
        {
            "inputs": inputs,
            "weights": digest(file),
            "implementation": digest(Path("experiments/wind.py")),
        },
    )
    print(digest(file), data["timing"])


if __name__ == "__main__":
    main()
