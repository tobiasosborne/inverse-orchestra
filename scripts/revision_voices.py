"""Freeze raw acoustic section likelihoods, train omitted-work folds, then revise."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from experiments.chamber.trajectory import chairs
from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.revision import voices
from experiments.revision.editor import write
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump
from .revision_crossfit import checked_models
from .revision_data import CROSSFIT, DIGEST, panel
from .revision_raw import ROOT, ROSTERS, Listening, load
from .revision_splits import RAW_SEAL

DEST = Path("runs/revision/voices")
OUT = Path("outputs/revision/voices")


def observe(job):
    key, path, roster, dest, arm = job
    listen = Listening()
    pool, y = load(path, key, roster, listen)
    seats = chairs(roster)
    if arm == "detector":
        data = listen.read(path, key)
        rows = [n for n in pool.primary if n.start >= pool.cut]
        dump(
            dest / key / "raw.json",
            {
                "seats": [asdict(c) for c in seats],
                "rows": [asdict(n) for n in rows],
                "cut": pool.cut,
            },
        )
        x = voices.detector(data, pool, seats)
    else:
        x = voices.auditions(y, pool, seats, arm)
    folder = dest / key
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / (arm + ".npy")).open("xb") as file:
        np.save(file, x, allow_pickle=False)


def capture(src, seal, dest, workers):
    verify_run(Path.cwd(), src, seal)
    spec = json.loads((src / "freeze.json").read_text())
    inputs = [
        *map(Path, spec["inputs"]),
        src / "seal.json",
        Path("experiments/revision/voices.py"),
        Path("experiments/revision/matching.py"),
        Path(__file__).relative_to(Path.cwd()),
    ]
    roster = json.loads(ROSTERS.read_text())
    items = panel()
    jobs = [
        (k, w, roster[k], dest / "features", arm)
        for arm in voices.METHODS
        for k, w in items.items()
    ]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "features" / k / "raw.json" for k in items],
        output_dirs=[dest / "features"],
        settings={"arms": list(voices.METHODS), "raw": seal, "workers": workers},
    )
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(observe, jobs))
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Measurements", digest, flush=True)
    return digest


def matrices(folder, k, method):
    src = folder / k
    prior = np.load(src / "detector.npy", allow_pickle=False)
    other = np.load(src / (method + ".npy"), allow_pickle=False)
    return voices.design(prior, other, method)


def answers(folder, key, reference):
    raw = json.loads((folder / key / "raw.json").read_text())
    sections = np.array([c["section"] for c in raw["seats"]])
    select = []
    labels = []
    for i, n in enumerate(raw["rows"]):
        actual = {
            t.chair.section
            for t in reference.attacks
            if t.pitch == n["pitch"] and abs(t.start - n["start"]) <= 0.10000001
        }
        if len(actual) == 1:
            select.append(i)
            labels.append(sections == actual.pop())
    return np.asarray(select), np.asarray(labels)


def one_fit(job):
    from .chamber_data import DEVELOPMENT
    from .chamber_reference import load_reference

    directory, out, keys, training = job
    groups = {k: [] for k in voices.METHODS}
    for r in training:
        key = r["files"][0]["sha256"]
        if key in keys:
            raise ValueError("Held-out work entered training")
        selected, labels = answers(
            directory, key, load_reference(r, DEVELOPMENT, shift_controls=False)
        )
        for k in voices.METHODS:
            groups[k].append((matrices(directory, key, k)[selected], labels))
    models = {}
    for k, group in groups.items():
        scale, w = voices.learn(group)
        models[k] = {"scale": scale.tolist(), "weights": w.tolist()}
    dump(out / (keys[0] + ".json"), models)
    return {"targets": keys, "training": [r["files"][0]["sha256"] for r in training]}


def fit(src, seal, dest, workers):
    from .chamber_data import DEVELOPMENT, panels, reference_files
    from .revision_train import folds

    outputs = verify_run(Path.cwd(), src, seal)
    rows = panels()["dev"]
    runs = list(folds(rows))
    inputs = [
        *map(Path, outputs),
        src / "seal.json",
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/chamber_reference.py"),
        Path("experiments/revision/voices.py"),
        Path("scripts/revision_train.py"),
        *(f for row in rows for f in reference_files(row, DEVELOPMENT)),
    ]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "folds.json"],
        output_dirs=[dest / "models"],
        settings={"features": seal, "targets": [keys for keys, _ in runs]},
    )
    with ProcessPoolExecutor(workers) as pool:
        indices = list(
            pool.map(
                one_fit,
                [(src / "features", dest / "models", keys, training) for keys, training in runs],
            )
        )
    dump(dest / "folds.json", indices)
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Fits", digest, flush=True)
    return digest


def one_edit(job):
    directory, models, key, output = job
    base = CROSSFIT / "predictions" / key
    score = Score.load(base / "unisons/ledger.json")
    clock = Clock.from_dict(
        json.loads((base / "attempt.json").read_text())["clocks"]["chamber"]["selected"]
    )
    raw = json.loads((directory / key / "raw.json").read_text())
    ordered = voices.chairs_from(raw["seats"])
    rows = [n["source"] for n in raw["rows"]]
    forecast = {}
    for k, settings in json.loads(models.read_text()).items():
        forecast[k] = voices.predict(
            matrices(directory, key, k), np.array(settings["scale"]), np.array(settings["weights"])
        )
    gains = np.load(directory / key / "joint.npy", allow_pickle=False)[:, :, 0]
    actions = voices.select(score, rows, ordered, forecast, gains)
    choices = {}
    seen = {(): {"path": "base"}}
    for arm, changes in actions.items():
        name = tuple(changes)
        if name not in seen:
            attacks = list(score.attacks)
            for i, j in changes:
                attacks[i] = replace(attacks[i], chair=ordered[j])
            try:
                new = write(score, tuple(attacks), clock)
                report = edition(new, output / arm)
                seen[name] = {"path": arm, "written": report["written"]}
            except Exception as exc:  # noqa: BLE001 - mark and grade each failure
                seen[name] = {"path": arm, "failure": str(exc)}
        choices[arm] = {**seen[name], "changes": changes}
    dump(
        output / "report.json",
        {"methods": choices, "probabilities": {k: x.tolist() for k, x in forecast.items()}},
    )


def edit(src, fit_path, fit_seal, dest, workers):
    assignment, files = checked_models(fit_path, fit_seal)
    spec = json.loads((fit_path / "freeze.json").read_text())
    observations = verify_run(Path.cwd(), src, spec["settings"]["features"])
    previous = CROSSFIT / "seal.json"
    if file_sha256(previous) != DIGEST:
        raise ValueError("Changed original seal")
    recorded = json.loads(previous.read_text())["outputs"]
    inputs = [
        previous,
        *files,
        *map(Path, observations),
        src / "seal.json",
        fit_path / "seal.json",
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/revision_crossfit.py"),
        Path("orchestra/notation.py"),
        Path("experiments/chamber/length.py"),
    ]
    for k in assignment:
        for name in ("attempt.json", "unisons/ledger.json", "unisons/concert.musicxml"):
            p = CROSSFIT / "predictions" / k / name
            if file_sha256(p) != recorded[str(p)]:
                raise ValueError("Changed original predictions")
            inputs.append(p)
    for folder in ("symphony/engraving", "symphony/expression", "experiments/revision"):
        inputs.extend(sorted(Path(folder).glob("*.py")))
    inputs.extend(
        Path("symphony") / (n + ".py")
        for n in ("chamber", "transcribe", "placement", "quantize", "score", "desks")
    )
    root = dest / "predictions"
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[root / k / "report.json" for k in assignment],
        output_dirs=[root],
        settings={
            "primary": "protected",
            "features": spec["settings"]["features"],
            "models": fit_seal,
            "workers": workers,
        },
    )
    jobs = [
        (src / "features", fit_path / "models" / (fold + ".json"), k, root / k)
        for k, fold in assignment.items()
    ]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(one_edit, jobs))
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Predictions", digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEST)
    parser.add_argument("--predictions", type=Path, default=OUT)
    parser.add_argument("--raw", type=Path, default=ROOT)
    parser.add_argument("--raw-seal", default=RAW_SEAL)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    measured = capture(args.raw, args.raw_seal, args.features / "measure", args.workers)
    trained = fit(args.features / "measure", measured, args.features / "fit", args.workers)
    edit(args.features / "measure", args.features / "fit", trained, args.predictions, args.workers)
