"""Measure post-seal concert solo lines against a separate, approximate MIDI performance."""

import argparse
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.score import Score

from .duet_data import dump
from .mahler_check import FPS, roll, spectrum, warp
from .mahler_reference_proxy import midi_roll
from .singing_proxy import compare, sample, vocal_roll

CODE = (
    Path(__file__),
    "scripts/singing_proxy.py",
    "scripts/mahler_check.py",
    "scripts/mahler_reference_proxy.py",
    "scripts/duet_data.py",
    "symphony/score.py",
)


def timeline(n, audio, midi):
    """Align the acoustic mixture to the full proxy. I–III are instrumental."""
    spec = spectrum(audio)
    if n <= 3:
        return np.zeros((len(spec), 128), bool)
    return vocal_roll(midi)[warp(spec, midi_roll(midi))]


def measurements(y, gold):
    return {
        "fraction": float(y.any(1).mean()),
        "pitch_frames": int(y.sum()),
        "aligned": compare(y, gold),
        "shifted": compare(y, np.roll(gold, FPS * 30, axis=0)),
    }


def check(root, seal, dest, *, names=("adapted",)):
    files = verify_run(Path.cwd(), root, seal)
    audio = {i: Path(f"data/mahler/{i}.mp3") for i in range(1, 6)}
    midi = {i: Path(f"data/grading/{i}.mid") for i in (4, 5)}
    source = {i: Path(f"outputs/symphony/reassigned-v2/{i}/ledger.json") for i in audio}
    paths = {i: root / "estimates" / (file_sha256(p) + ".npz") for i, p in audio.items()}
    for p in paths.values():
        if str(p) not in files:
            raise ValueError(f"Missing sealed concert analysis {p}")
    report = dest / "summary.json"
    frozen = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            *CODE,
            *audio.values(),
            *source.values(),
            *midi.values(),
            *paths.values(),
            root / "seal.json",
        ],
        outputs=[report],
        settings={
            "development": True,
            "forecast": seal,
            "methods": list(names),
            "timebase_hz": FPS,
        },
    )
    output = {}
    for i, wave in audio.items():
        ref = timeline(i, wave, midi.get(i))
        old = Score.load(source[i]).attacks
        prior = roll([(a.start, a.end, a.pitch) for a in old if a.part in (12, 13)], len(ref))
        anyone = roll([(a.start, a.end, a.pitch) for a in old if a.part != 18], len(ref))
        row = {
            "orchestra": measurements(prior, ref),
            "supported_by_any_instrument": compare(anyone, ref)["recall"],
        }
        with np.load(paths[i], allow_pickle=False) as data:
            for name in names:
                y = sample(data[name + "_pitch"], len(ref))
                row[name] = measurements(y, ref)
        output[str(i)] = row
        print(
            i,
            "any-part recall",
            round(row["supported_by_any_instrument"], 3),
            {
                k: round(row[k]["aligned"]["pitch_set_f1"] if i > 3 else row[k]["fraction"], 4)
                for k in ("orchestra", *names)
            },
            flush=True,
        )
    dump(report, output)
    signature = frozen.seal()
    verify_run(Path.cwd(), dest, signature)
    print("Proxy seal", signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("digest")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--names", nargs="+", default=["adapted"])
    args = p.parse_args()
    check(args.run, args.digest, args.out, names=args.names)
