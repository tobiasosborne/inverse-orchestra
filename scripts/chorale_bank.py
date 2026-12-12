"""Build a library of single-note spectra. Only the two training songs are read."""

import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from orchestra.chorale_timbre import spectrum

TRAIN = Path("runs/candidate/01_AudioAndAnnotations")
JAN = "Jan_DuGrosserSchmerzensmann"
GES = "Gesius_DuFriedensfuerstHerrJesuChrist"
EXAMPLES = {
    "Alto saxophone": (JAN, "01_as"),
    "Flugelhorn": (JAN, "01_fh"),
    "Flute": (JAN, "01_fl"),
    "Oboe": (JAN, "01_ob"),
    "Trumpet": (JAN, "01_tp"),
    "Clarinet": (JAN, "02_cl"),
    "English horn": (JAN, "02_eh"),
    "Baritone horn": (JAN, "03_bar"),
    "Baritone saxophone": (JAN, "03_bs"),
    "Bass clarinet": (JAN, "04_bcl"),
    "Trombone": (JAN, "04_tb"),
    "Tuba": (JAN, "04_tba"),
    "Horn": (GES, "03_fho"),
}


def train():
    bank = {}
    for name, (piece, track) in EXAMPLES.items():
        root = TRAIN / piece
        audio, sr = sf.read(root / "tracks_normalized" / f"{track}.wav")
        rows = []
        with (root / "annotations" / f"{track}_notes.csv").open() as f:
            for r in csv.DictReader(f):
                duration = float(r["DURATION"])
                if duration < 0.18:
                    continue
                pitch = round(69 + 12 * np.log2(float(r["VALUE"]) / 440))
                t = float(r["TIME"]) + duration / 2
                rows.append(np.r_[pitch, spectrum(audio, sr, t, pitch)])
        bank[name] = np.array(rows)
    print(len(bank), "classes", sum(map(len, bank.values())), "examples")
    Path("weights").mkdir(exist_ok=True)
    np.savez_compressed("weights/chorale.npz", **bank)


if __name__ == "__main__":
    train()
