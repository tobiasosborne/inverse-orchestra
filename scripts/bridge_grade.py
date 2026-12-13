"""Development comparison of independent and paired voice evidence, after both forecasts."""

import argparse
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run

from .bridge_voice import TAKES
from .duet_data import dump
from .mahler_check import spectrum, warp
from .mahler_reference_proxy import midi_roll
from .singing_proxy import compare, sample, vocal_roll
from .solo_check import DIGEST, MIDI
from .solo_print_grade import KEYS, PRIVATE, sequence
from .urlicht_print import load


def grade(forecast, digest, out):
    predictions = verify_run(Path.cwd(), forecast, digest)
    if file_sha256(MIDI) != DIGEST:
        raise ValueError("Wrong vocal proxy")
    key, pin = KEYS["initial"]
    truth, checked = load(PRIVATE / key, pin)
    if not truth["complete"]:
        raise ValueError("Incomplete vocal staff")
    notes = [r["item"]["pitch"] for r in checked["spans"] if r["kind"] == "notes"]
    report = out / "grades.json"
    files = [
        *predictions,
        MIDI,
        PRIVATE / key,
        *[p[0] for p in TAKES.values()],
        Path(__file__),
        *[
            f"scripts/{k}.py"
            for k in (
                "solo_check",
                "solo_print_grade",
                "urlicht_print",
                "duet_data",
                "mahler_check",
                "mahler_reference_proxy",
                "singing_proxy",
                "bridge_voice",
            )
        ],
    ]
    stamp = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        outputs=[report],
        settings={
            "forecast": digest,
            "development": True,
            "grade": "initial print pitch order plus time-aligned MIDI pitch set",
        },
    )
    grades = {}
    full = midi_roll(MIDI)
    voice = vocal_roll(MIDI)
    for label, (wav, *_) in TAKES.items():
        path = forecast / (label + ".npz")
        if str(path) not in predictions:
            raise ValueError("Missing sealed reading")
        index = warp(spectrum(wav), full)
        reference = voice[index]
        rows = {}
        with np.load(path, allow_pickle=False) as data:
            for field in sorted(data.files):
                if not field.endswith("_notes"):
                    continue
                method = field.removesuffix("_notes")
                y = sample(data[method + "_pitch"], len(index))
                ordered = sequence(data[field][:, 2].astype(int).tolist(), notes)
                if len(data[field]) != ordered["predicted"]:
                    raise ValueError("Dropped vocal attacks")
                compare_frames = compare(y, reference)
                rows[method] = {"order": ordered, "aligned": compare_frames}
                print(
                    label,
                    method,
                    ordered["matched"],
                    ordered["predicted"],
                    round(ordered["f1"], 4),
                    round(compare_frames["pitch_set_f1"], 4),
                    flush=True,
                )
        grades[label] = rows
    dump(report, grades)
    sig = stamp.seal()
    verify_run(Path.cwd(), out, sig)
    print("Paired grade", sig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    grade(a.run, a.seal, a.out)
