"""Fix activation costs on two calibration works or write the held forecast."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.choir_read import VERSION
from experiments.choir_read.decode import choose, trace
from experiments.choir_read.infer import (
    PRIMARY,
    decisions,
    noteset,
    open_config,
    options,
    reader,
    same_budget,
    unwrap,
)
from experiments.choir_read.model import KEYS
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.singing import PITCH_MIN

from .choir_read_data import BASE, DATASETS
from .choir_read_fit import configure, sources
from .choir_read_views import LOCAL
from .duet_data import dump

CAL = BASE / "calibration"
HELD = Path("outputs/choir-read/held")
CORE = ("equal", "quiet", "crowd", "unaccompanied")
CUTS = (0.005, 0.01, 0.02, 0.035, *np.arange(0.05, 0.73, 0.025).round(3))


def code():
    return [
        *sources(),
        Path("scripts/choir_read_round.py"),
        *(Path("experiments/choir_read") / (k + ".py") for k in ("read", "decode", "infer")),
        Path("experiments/lied/audio.py"),
    ]


def target_set(y):
    """Integer concert pitches. Reject times with any unknown part for set scoring."""
    labels = np.rint(y).astype(int) - PITCH_MIN
    cells = np.zeros((len(y), KEYS, y.shape[-1]), bool)
    i, j, t = np.nonzero((labels >= 0) & (labels < KEYS))
    cells[i, labels[i, j, t], t] = True
    return cells, (y >= 0).all(axis=1)


def measurements(score, mask, gold, truth):
    heard = score & mask[:, None, :]
    right = (heard & gold).sum()
    est = heard.sum()
    return float(2 * right / max(1, est + truth)), float(
        heard.any(axis=1).sum() / max(1, mask.sum())
    )


def calibrate(scores, gold, valid, cases):
    groups = (*CORE, "independent", "orchestra")
    kinds = np.array([v["kind"] for v in cases])
    masks = {k: (kinds[:, None] == k) & valid for k in groups}
    totals = {k: int((mask[:, None] & gold).sum()) for k, mask in masks.items()}
    curves = {}
    thresholds = {}
    for name, z in scores.items():
        records = []
        for cutoff in CUTS:
            est = choose(z, cutoff, smooth=name != "raw")
            outcome = {k: measurements(est, mask, gold, totals[k]) for k, mask in masks.items()}
            value = (
                np.mean([outcome[k][0] for k in CORE])
                + 0.10 * outcome["independent"][0]
                - 0.45 * outcome["orchestra"][1]
            )
            records.append(
                {"threshold": float(cutoff), "objective": float(value), "scores": outcome}
            )
        winner = max(records, key=lambda r: r["objective"])
        thresholds[name] = winner["threshold"]
        curves[name] = records
        print(
            name,
            thresholds[name],
            *[round(winner["scores"][k][0], 3) for k in (*CORE, "independent")],
            "false",
            round(winner["scores"]["orchestra"][1], 4),
            flush=True,
        )
    return thresholds, curves


def run(args):
    split = args.split
    fit = split == "dev"
    audio = args.data / split
    source = args.views / split
    verified = verify_run(Path.cwd(), audio, args.audio_seal)
    sensors = verify_run(Path.cwd(), source, args.views_seal)
    if json.loads((source / "freeze.json").read_text())["settings"]["seal"] != args.audio_seal:
        raise ValueError("Mismatched vocal and orchestral inputs")
    inputs = [
        *code(),
        audio / "seal.json",
        source / "seal.json",
        *map(Path, sensors),
        audio / "waves.npy",
    ]
    if str(audio / "waves.npy") not in verified:
        raise ValueError("Unsigned waves")
    out = args.out or (CAL if fit else HELD)
    if fit:
        weights = {}
        if not args.fit:
            raise ValueError("Supply the local fits and seals")
        for folder, digest in args.fit:
            p = Path(folder)
            trusted = verify_run(Path.cwd(), p, digest)
            net = p / "net.npz"
            if json.loads((p / "freeze.json").read_text())["settings"]["mode"] != "full":
                raise ValueError("These predictions require complete networks")
            weights[str(net)] = trusted[str(net)]
            inputs.extend([net, p / "seal.json"])
        inputs.extend([audio / "labels.npy", audio / "cases.json"])
        config = {"version": VERSION, "weights": weights, "primary": PRIMARY}
        outputs = [out / "config.json", out / "curves.json"]
    else:
        config = open_config(args.config, args.digest)
        inputs.extend([args.config, *map(Path, config["weights"])])
        outputs = [out / "predictions.npz"]
    stamp = begin_run(
        Path.cwd(),
        out,
        inputs=inputs,
        outputs=outputs,
        settings={
            "stage": split,
            "data": args.audio_seal,
            "observations": args.views_seal,
            "primary": PRIMARY,
            "device": args.device,
            "digest": args.digest,
        },
    )
    configure(args.device)
    model = reader(config, args.device)
    mono = np.load(audio / "waves.npy", mmap_mode="r", allow_pickle=False)
    nominal, fused = model.exercises(mono)
    combined = unwrap(fused)
    with np.load(source / "views.npz", allow_pickle=False) as v:
        scores = options(combined, unwrap(nominal), v["parts"], v["register"])
        solo = np.stack([noteset(line[None]) for line in v["solo"]])
        any_pitch = v["parts"][:, 0] > 0
    if fit:
        gold, valid = target_set(np.load(audio / "labels.npy", allow_pickle=False))
        cuts, curves = calibrate(
            scores, gold, valid, json.loads((audio / "cases.json").read_text())
        )
        dump(out / "curves.json", curves)
        dump(out / "config.json", {**config, "cuts": cuts})
        print("Config", file_sha256(out / "config.json"))
    else:
        sets = decisions(scores, config["cuts"])
        sets["solo"] = solo
        sets["any_voice"] = scores["raw"] > 0
        sets["any_pitch"] = any_pitch
        sets["equal_votes"] = np.stack(
            [same_budget(s, t) for s, t in zip(scores["raw"], sets[PRIMARY], strict=True)]
        )
        lines = np.stack([trace(s, p) for s, p in zip(sets[PRIMARY], combined.roles, strict=True)])
        if not np.array_equal(np.stack([noteset(x) for x in lines]), sets[PRIMARY]):
            raise ValueError("Role reconstruction mismatch")
        with outputs[0].open("xb") as file:
            np.savez_compressed(file, **sets, lines=lines)
    h = stamp.seal()
    verify_run(Path.cwd(), out, h)
    print(
        split,
        h,
        "peak MiB",
        round(torch.cuda.max_memory_reserved() / 2**20) if args.device == "cuda" else 0,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("audio_seal")
    p.add_argument("views_seal")
    p.add_argument("--data", type=Path, default=DATASETS)
    p.add_argument("--views", type=Path, default=LOCAL)
    p.add_argument("--fit", action="append", nargs=2, metavar=("FOLDER", "SEAL"))
    p.add_argument("--out", type=Path)
    p.add_argument("--config", type=Path, default=CAL / "config.json")
    p.add_argument("--digest")
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    run(p.parse_args())
