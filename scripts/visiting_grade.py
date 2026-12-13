"""Measure compact settings against the corresponding separate concert intervals."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import soxr

from experiments.provenance import file_sha256, verify_run
from experiments.soloist.colour import motion, observations
from experiments.visiting.catalogue import (
    FORECAST,
    LENGTH,
    PAIRS,
    checked,
    intervals,
    materials,
    read,
)
from experiments.visiting.features import descriptor, distance
from experiments.visiting.model import RATE
from experiments.visiting.play import group
from scripts.visiting_predict import wave_hash
from symphony.score import Score


def gestures(wave, events):
    if not events:
        return []
    x = soxr.resample(wave.mean(1), RATE, 16000)
    out = []
    for event in events:
        _, _, track, step = observations(x, event)
        mark = motion(track, step)
        if mark:
            out.append(mark)
    return out


def evaluate(folder, row):
    piece, take, start = row["piece"], row["take"], row["start"]
    audio, path = materials(piece, take)
    with np.load(folder / row["file"], allow_pickle=False) as data:
        if set(data.files) != set(row["waves"]):
            raise ValueError("Missing or unexpected forecast")
        for k in data.files:
            if row["waves"][k] != wave_hash(data[k]):
                raise ValueError("Waveform digest changed")
        target = read(audio, start, start + LENGTH)
        features = descriptor(target)
        events = []
        if piece == "aria":
            for _, a in Score.load(path).rows():
                if group(a.part) == 4 and start <= a.start < a.end <= start + LENGTH:
                    events.append(replace(a, start=a.start - start, end=a.end - start))
        results = {}
        pulses = {"source": gestures(target, events)}
        for name in data.files:
            wave = data[name]
            results[name] = distance(features, descriptor(wave))
            pulses[name] = gestures(wave, events)
    return {
        "piece": piece,
        "take": take,
        "start": start,
        "events": len(events),
        "motion": pulses,
        "errors": results,
    }


def summarize(rows):
    by_recording = {}
    for name in PAIRS:
        subset = [r for r in rows if r["take"] == name]
        scores = {}
        for variant in subset[0]["errors"]:
            metrics = {
                k: float(np.mean([r["errors"][variant][k] for r in subset]))
                for k in subset[0]["errors"][variant]
            }
            wins = sum(r["errors"]["full"]["bands"] < r["errors"][variant]["bands"] for r in subset)
            scores[variant] = {"mean": metrics, "full_wins": wins}
        vibrato = {}
        for variant in subset[0]["motion"]:
            events = [x for r in subset for x in r["motion"][variant]]
            vibrato[variant] = {
                "n": len(events),
                "median": np.median(events, axis=0).tolist() if events else None,
            }
        by_recording[name] = {"n": len(subset), "scores": scores, "vibrato": vibrato}
    macro = {
        variant: {
            k: float(np.mean([r["scores"][variant]["mean"][k] for r in by_recording.values()]))
            for k in tab["mean"]
        }
        for variant, tab in by_recording[PAIRS[0]]["scores"].items()
    }
    return {"recordings": by_recording, "macro": macro}


def grade(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    verify_run(Path.cwd(), args.run, args.prediction_seal)
    settings = json.loads((args.run / "freeze.json").read_text())["settings"]
    if settings["development"] != args.development:
        raise ValueError("Wrong audio release")
    manifest = json.loads((args.run / "waves.json").read_text())
    panel = list(intervals(args.development))
    if [(r["piece"], r["take"], r["start"]) for r in manifest] != panel:
        raise ValueError("Unexpected intervals")
    for path in {materials(p, t)[0] for p, t, _ in panel}:
        checked(path)
    rows = [evaluate(args.run, row) for row in manifest]
    report = {
        piece: summarize([r for r in rows if r["piece"] == piece])
        for piece in sorted({p for p, _, _ in panel})
    }
    verify_run(Path.cwd(), args.run, args.prediction_seal)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(
            {"prediction": args.prediction_seal, "summary": report, "blocks": rows},
            f,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    for piece, summary in report.items():
        print(piece)
        for key, metrics in summary["macro"].items():
            print(
                key,
                *[
                    round(summary["recordings"][k]["scores"][key]["mean"]["bands"], 3)
                    for k in PAIRS
                ],
                {name: round(v, 3) for name, v in metrics.items()},
            )
    print("Grade", file_sha256(args.out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_seal")
    parser.add_argument("--run", type=Path, default=FORECAST)
    parser.add_argument("--out", type=Path, default=Path("outputs/visiting/grade.json"))
    parser.add_argument("--development", action="store_true")
    grade(parser.parse_args())
