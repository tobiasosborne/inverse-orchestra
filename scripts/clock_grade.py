"""Re-read every signed ungrouped part, preserving reference multiplicity and missing support."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf

from experiments.provenance import begin_run, verify_run

from .clock_listen import READINGS
from .clock_transfer import OUT, all_inputs, panel, verify
from .duet_data import dump
from .live_acquire import _verify_stream
from .live_grade import _clock_grade
from .live_grader import _live_panel, read_attacks, read_reference


def one(job):
    directory, info = job
    identifier = info["id"]
    key = info["audio"]["sha256"]
    path = directory / "grading" / (identifier + ".csv")
    with path.open("rb") as f:
        _verify_stream(f, info["labels"])
    audio = sf.info(directory / "audio" / (key + ".wav"))
    reference = read_reference(path, frames=audio.frames, sample_rate=audio.samplerate)
    base = directory / "predictions" / key
    events = read_attacks(base / "attacks.json")
    reports = {}
    for name in READINGS:
        arm = json.loads((base / (name + ".json")).read_bytes())
        result = _clock_grade(base, arm, reference, events, None, None, "ungrouped")
        reports[name] = {
            k: v
            for k, v in result.items()
            if not k.startswith(("nominal", "corroborated", "native", "midi"))
        }
    return identifier, reports


def grade(run, seal, out, workers):
    print("First-attempt failures", verify(run, seal), flush=True)
    metadata = panel()["recordings"]
    inputs = [
        *all_inputs(),
        run / "seal.json",
        run / "freeze.json",
        *(run / "grading" / (r["id"] + ".csv") for r in metadata),
    ]
    output = out / "grades.json"
    stamp = begin_run(
        Path.cwd(),
        out,
        inputs=inputs,
        outputs=[output],
        settings={
            "first": seal,
            "unit": "work",
            "reading": "entrance",
            "metric": "elapsed_pitch_onset",
            "bootstrap": 20000,
            "seed": 6251,
        },
    )
    by_arm = {key: {} for key in READINGS}
    with ProcessPoolExecutor(workers) as pool:
        for i, record in pool.map(one, [(run, t) for t in metadata]):
            for tag, v in record.items():
                by_arm[tag][i] = v
    summary = {
        tag: _live_panel(group, metadata, control=by_arm["original"])
        for tag, group in by_arm.items()
    }
    verify(run, seal)
    dump(output, {"prediction_seal": seal, "per_recording": by_arm, "summary": summary})
    digest = stamp.seal()
    verify_run(Path.cwd(), out, digest)
    for k, item in summary.items():
        print(
            k,
            {
                m: round(v["mean_f1"] * 100, 2)
                for m, v in item["work_balanced"].items()
                if v["mean_f1"] is not None
            },
        )
    print("Grade seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--run", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=Path("outputs/clock-transfer/grade"))
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    a = p.parse_args()
    grade(a.run, a.seal, a.out, a.workers)
