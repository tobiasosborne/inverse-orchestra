"""Audit predictions without references. Open note labels only for the separate grade."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.lied.infer import Performance
from experiments.lied.measure import Reference, count, summarize
from experiments.lied.study import CONTROLS, CORE
from experiments.provenance import file_sha256, verify_run
from experiments.singing import FPS
from scripts.lied_data import HOME

AUDIO = HOME / "audio"
ANSWERS = HOME / "answers"
FIRST = Path("outputs/lied/first")
METHODS = (*CORE, *CONTROLS)


def audit(prediction, seal, audio):
    result = verify_run(Path.cwd(), prediction, seal)
    runs = {Path(key).stem: Path(key) for key in result}
    paths = {p.stem: p for p in (audio / "wav").glob("*.wav")}
    if len(runs) != 14 or set(paths) != set(runs) or len(result) != len(runs):
        raise ValueError("Expected one forecast for every recording")
    fields = {"samples", "sample_rate"} | {
        f"{k}_{field}" for k in METHODS for field in ("pitch", "presence", "notes")
    }
    support = {}
    for h, file in paths.items():
        if file_sha256(file) != h:
            raise ValueError("Different audio bytes")
        info = sf.info(file)
        n = (info.frames * FPS + info.samplerate - 1) // info.samplerate
        with np.load(runs[h], allow_pickle=False) as data:
            if (
                set(data.files) != fields
                or int(data["samples"]) != info.frames
                or int(data["sample_rate"]) != info.samplerate
            ):
                raise ValueError("Unexpected methods or sample count")
            for key in METHODS:
                pitch, prob, notes = [data[f"{key}_{k}"] for k in ("pitch", "presence", "notes")]
                if not (
                    pitch.shape == prob.shape == (n,)
                    and notes.ndim == 2
                    and notes.shape[1] == 4
                    and np.all((0 <= pitch) & (pitch <= 127))
                    and np.all((-1e-6 <= prob) & (prob <= 1.000001))
                    and np.isfinite(notes).all()
                    and np.all(notes[:, 1] > notes[:, 0])
                    and np.all(notes[:, 0] >= 0)
                    and np.all(notes[:, 1] <= info.duration + 1e-7)
                    and np.all(notes[1:, 0] >= notes[:-1, 1])
                    and np.all(
                        (notes[:, 2] >= 1)
                        & (notes[:, 2] <= 127)
                        & (notes[:, 2] == np.round(notes[:, 2]))
                    )
                    and np.all((notes[:, 3] >= 0) & (notes[:, 3] <= 1.000001))
                ):
                    raise ValueError(f"Bad event or frame support in {h} {key}")
                if key not in ("original", "calibrated", "smooth", "frames"):
                    Performance(pitch, prob, notes).validate(info.duration)
            support[h] = [n, len(data["adapted_notes"])]
    return runs, support


def tally(ref, pitch, notes):
    stats = count(ref, pitch, notes)
    truth, _ = ref.frames(len(pitch))
    unison = np.zeros(len(pitch), bool)
    times = np.arange(len(pitch)) / FPS
    for (a, b), key in zip(np.searchsorted(times, ref.piano[:, :2]), ref.piano[:, 2], strict=True):
        unison[a:b] |= truth[a:b] == key
    ok = (truth > 0) & (np.abs(pitch - truth) <= 0.5)
    stats["unison"] = int(unison.sum())
    stats["unison_correct"] = int((unison & ok).sum())
    return stats


def report(trials):
    panels = {k: summarize(rows) for k, rows in trials.items()}
    for key, panel in panels.items():
        total = panel["total"]["counts"]
        panel["unison_recall"] = total["unison_correct"] / max(1, total["unison"])
        panel["other_recall"] = (total["correct"] - total["unison_correct"]) / max(
            1, total["voiced"] - total["unison"]
        )
        print(key, {k: round(v, 5) for k, v in panel["macro"].items()})
    return panels


def grade(forecast_seal, label_seal, output, prediction=FIRST, audio=AUDIO, answers=ANSWERS):
    if output.exists():
        raise FileExistsError(output)
    forecasts, support = audit(prediction, forecast_seal, audio)
    verify_run(Path.cwd(), answers, label_seal)
    freeze = json.loads((answers / "freeze.json").read_text())
    if freeze["settings"]["prediction"] != forecast_seal:
        raise ValueError("Different prediction at label release")
    pairs = json.loads((answers / "pairs.json").read_text())
    if len(pairs) != len(forecasts) or {r["wave"] for r in pairs} != set(forecasts):
        raise ValueError("Missing or repeated association")
    trials = {key: [] for key in METHODS}
    for row in pairs:
        truth = Reference.load(answers / "csv" / (row["notes"] + ".csv"))
        with np.load(forecasts[row["wave"]], allow_pickle=False) as data:
            for name, series in trials.items():
                stats = tally(truth, data[f"{name}_pitch"], data[f"{name}_notes"])
                series.append({**row, "counts": stats})
    panels = report(trials)
    audit(prediction, forecast_seal, audio)
    verify_run(Path.cwd(), answers, label_seal)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as f:
        json.dump(
            {
                "prediction": forecast_seal,
                "answers": label_seal,
                "support": support,
                "methods": panels,
                "recordings": trials,
            },
            f,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    print("Grade", file_sha256(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_seal")
    parser.add_argument("label_seal")
    parser.add_argument("--prediction", type=Path, default=FIRST)
    parser.add_argument("--audio", type=Path, default=AUDIO)
    parser.add_argument("--answers", type=Path, default=ANSWERS)
    parser.add_argument("--output", type=Path, default=Path("outputs/lied/grade.json"))
    a = parser.parse_args()
    grade(a.prediction_seal, a.label_seal, a.output, a.prediction, a.audio, a.answers)
