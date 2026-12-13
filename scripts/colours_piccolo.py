"""Optional local noncommercial evaluation on UPF Good-sounds v1.1 (CC BY-NC 4.0)."""

import argparse
import io
import json
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from experiments.colours import Colours
from experiments.colours.material import ROOT, audio
from experiments.colours.score import distance, measure
from experiments.library import Note, Player
from experiments.provenance import begin_run, file_sha256, verify_run
from scripts.colours_fit import BANK
from scripts.colours_grade import summarize
from scripts.colours_predict import RUN

BASE = "https://zenodo.org/records/4588740/files/"
SOURCE = ROOT / "piccolo"
CHALLENGE = SOURCE / "challenge"
SIZE = 13906331564
# Byte ranges are half-open. The 96 chosen records are consecutive in this ZIP64.
RANGES = {"index.bin": (13903854170, SIZE), "neumann.bin": (9083867216, 9112299238)}
DIGESTS = {
    "sounds.json": "445db6151e8029b27c598f156f6de9234f61e2342bd2ff105949b3ea074ca19b",
    "takes.json": "6c8467d955a21bac40ab151c3de763f7d7bbfce4a2616255675c556ab22517c9",
    "index.bin": "add726dc22d348b741868da207129b7fe90228fc0d2bf963eb14b3440342e202",
    "neumann.bin": "42424d583c43b9cf259d4974fc192e7c372c05abba785af0d114eed7e1c6c774",
}


def fetch(key):
    path = SOURCE / key
    if not path.exists():
        SOURCE.mkdir(parents=True, exist_ok=True)
        args = ["curl", "-fsSL", "--retry", "3"]
        if key in RANGES:
            a, b = RANGES[key]
            args += [
                "--range",
                f"{a}-{b - 1}",
                "--max-filesize",
                str(b - a),
                BASE + "good-sounds.zip",
            ]
        else:
            args += ["--max-filesize", "5000000", BASE + key]
        temp = path.with_suffix(".partial")
        subprocess.run([*args, "-o", temp], check=True)
        if file_sha256(temp) != DIGESTS[key]:
            raise ValueError(f"Download mismatch for {key}")
        temp.replace(path)
    if file_sha256(path) != DIGESTS[key]:
        raise ValueError(f"Source changed for {key}")
    return path


class Slices(io.RawIOBase):
    """Provide ZipFile read access only to the index and selected takes."""

    def __init__(self):
        self.offset = 0
        self.data = [(a, b, fetch(key).read_bytes()) for key, (a, b) in RANGES.items()]

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, SIZE)[whence] + offset
        return self.offset

    def read(self, size=-1):
        start = self.offset
        end = SIZE if size < 0 else min(start + size, SIZE)
        for a, b, data in self.data:
            if a <= start <= end <= b:
                self.offset = end
                return data[start - a : end - a]
        raise OSError("Unrequested archive member")


def panel():
    sounds = {
        r["id"]: r["semitone"] + 12
        for r in json.loads(fetch("sounds.json").read_text()).values()
        if r["instrument"] == "piccolo"
        and r["klass"] == "good-sound"
        and r["pitch_reference"] == 442
    }
    takes = {
        "good-sounds/" + r["filename"]: sounds[r["sound_id"]]
        for r in json.loads(fetch("takes.json").read_text()).values()
        if r["sound_id"] in sounds and r["microphone"] == "neumann"
    }
    if len(takes) != 96 or set(takes.values()) != set(range(74, 107)):
        raise ValueError("Unexpected piccolo panel")
    return takes


def predict(args):
    verify_run(Path.cwd(), args.first, args.seal)
    frozen_inputs = json.loads((args.first / "freeze.json").read_text())["inputs"]
    expected = {Path(k).name: v for k, v in frozen_inputs.items() if k.endswith(".npz")}
    actual = {name: file_sha256(args.bank / name) for name in ("pitched.npz", "drums.npz")}
    if expected != actual:
        raise ValueError("Bank differs from the original study")
    model = Colours(args.bank, a4_hz=442)
    pitches = sorted(set(panel().values()))
    frozen = begin_run(
        Path.cwd(),
        args.run,
        inputs=[
            Path(__file__),
            Path("benchmarks/colours-piccolo.md"),
            *[fetch(k) for k in DIGESTS],
            args.first / "seal.json",
            *[args.bank / k for k in ("pitched.npz", "drums.npz")],
            *Path("experiments/colours").glob("*.py"),
            *Path("experiments/library").glob("*.py"),
            *Path("symphony/performance").glob("*.py"),
            "scripts/colours_grade.py",
        ],
        outputs=[args.run / f"{p}.npz" for p in pitches],
        settings={
            "upf": DIGESTS,
            "original_seal": args.seal,
            "pitches": pitches,
            "velocity": 80,
            "duration": 2.2,
            "seed": 931,
            "a4_hz": 442,
        },
    )
    for p in pitches:
        note = Note("Piccolo", p, 0, 2.2, 80)
        player = Player("Piccolo", seed=931)
        waves = {
            variant: model.tone(note, player, variant=variant) for variant in ("fallback", "full")
        }
        np.savez_compressed(args.run / f"{p}.npz", **waves)
    print("seal", frozen.seal())


def grade(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    verify_run(Path.cwd(), args.run, args.seal)
    rows = []
    with ZipFile(Slices()) as archive:
        for path, pitch in sorted(panel().items()):
            source = SimpleNamespace(instrument="Piccolo", local=io.BytesIO(archive.read(path)))
            target = measure(audio(source))
            with np.load(args.run / f"{pitch}.npz") as waves:
                arms = {k: distance(target, measure(waves[k])) for k in waves.files}
            rows.append({"pitch": pitch, "arms": arms, "label": "Piccolo_external"})
    summary = summarize(rows)["Piccolo_external"]
    pitches = Counter(r["pitch"] for r in rows)
    for k in summary["full"]:
        summary["full"][k]["pitch_wins"] = sum(
            sum(r["arms"]["full"][k] - r["arms"]["fallback"][k] for r in rows if r["pitch"] == p)
            < 0
            for p in pitches
        )
    verify_run(Path.cwd(), args.run, args.seal)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(
            {"seal": args.seal, "summary": summary, "individual": rows},
            f,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("predict", "grade"))
    parser.add_argument("seal", help="Original prediction seal for predict, piccolo seal for grade")
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--first", type=Path, default=RUN)
    parser.add_argument("--run", type=Path, default=CHALLENGE)
    parser.add_argument("--output", type=Path, default=Path("outputs/colours/piccolo.json"))
    args = parser.parse_args()
    (predict if args.step == "predict" else grade)(args)


if __name__ == "__main__":
    main()
