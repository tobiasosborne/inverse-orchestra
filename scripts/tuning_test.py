"""Confirm frequency calibration against two paired controls before releasing labels."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.hammer.evidence import demodulate, features, pitches
from experiments.hammer.network import detect

from .bow_play import BANK
from .duet_data import CACHE, dump, rows, sha
from .external_duet_grade import paired, reference
from .fetch import download
from .hammer_external import models, state
from .hammer_external_grade import families, metrics
from .hammer_fit import posterior
from .hammer_tuning import adjust, tuning
from .tuning_panel import DEST, ROOT, panel, url

ARMS = {"opposite": -1, "fixed": 0, "tuned": 1}
GROUPS = {
    k: members
    for k, members in families().items()
    if k != "native" and "scratch" not in k and not k.endswith("_add")
}


def settings():
    base = np.median([tuning(CACHE / (r["sha256"] + ".npz")) for r in rows("train")])
    source = state()
    return {
        "panel": panel(),
        "models": source["models"],
        "components": source["source"],
        "files": {
            str(p): sha(p)
            for p in (
                Path("benchmarks/piano-tuning.md"),
                Path("scripts/tuning_test.py"),
                Path("scripts/tuning_panel.py"),
                Path("scripts/hammer_tuning.py"),
                Path("scripts/hammer_external_grade.py"),
            )
        },
        "training_cents": float(base),
    }


def estimate(wav, hz, base, nets, device):
    from dettato import audio
    from dettato.grouper import retune

    x, rate = sf.read(wav)
    cents = retune.tuning(audio.load(str(wav)).at(16000))[0]
    predictions = {}
    for arm, sign in ARMS.items():
        grid = adjust(hz, base, cents, sign) if sign else hz
        z = demodulate(x, rate, grid)
        phase, amplitude = [torch.from_numpy(features(z, k)).to(device) for k in (True, False)]
        for name, (net, t) in nets.items():
            value = posterior(net, amplitude if name == "amplitude" else phase)
            predictions[arm + "_" + name] = detect(value, t)
    return cents, predictions


def methods():
    return {f"{arm}_{name}" for arm in ARMS for group in GROUPS.values() for name in group}


def predict():
    if DEST.exists() or (ROOT / "grading").exists():
        raise FileExistsError("Preserve earlier predictions")
    original, adapted = models()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {
        **original,
        **{k: (m, t["solo"]) for k, (m, t) in adapted.items() if "-scratch-" not in k},
    }
    for net, _ in nets.values():
        net.to(device, memory_format=torch.channels_last)
    initial = settings()
    dump(DEST / "freeze.json", initial)
    with np.load(BANK) as bank:
        hz = pitches(dict(bank))
    files = {}
    failed = {}
    for key in sorted(initial["panel"]):
        wav = ROOT / "audio" / (key + ".wav")
        try:
            cents, outputs = estimate(wav, hz, initial["training_cents"], nets, device)
        except Exception as exc:  # noqa: BLE001 - mark failures rather than dropping works
            cents, outputs = 0.0, {k: np.empty((0, 3)) for k in methods()}
            failed[key] = repr(exc)
        if set(outputs) != methods():
            raise ValueError("Unexpected arm")
        f = DEST / (key + ".npz")
        np.savez_compressed(f, sha256=key, cents=cents, **outputs)
        files[key] = sha(f)
        print(len(files), len(failed), flush=True)
    if initial != settings():
        raise ValueError("Changed inputs")
    dump(
        DEST / "seal.json", {"freeze": sha(DEST / "freeze.json"), "files": files, "failed": failed}
    )
    print("Predictions", sha(DEST / "seal.json"), flush=True)


def verify():
    seal = json.loads((DEST / "seal.json").read_text())
    f = DEST / "freeze.json"
    initial = json.loads(f.read_text())
    if sha(f) != seal["freeze"] or settings() != initial:
        raise ValueError("Source changed")
    if seal["files"] != {k: sha(DEST / (k + ".npz")) for k in initial["panel"]}:
        raise ValueError("Predictions changed")
    return initial["panel"]


def grade_recording(item):
    key, record = item
    id_ = record["id"]
    f = download(url(id_) + ".csv", ROOT / "grading" / (id_ + ".csv"))
    notes = reference(f)
    if np.any(notes[:, 3]):
        raise ValueError("Non-piano reference")
    with np.load(DEST / (key + ".npz")) as z:
        if str(z["sha256"]) != key:
            raise ValueError("Mismatched audio")
        scores = {name: metrics(notes, z[name])["100"] for name in sorted(methods())}
        return {
            **record,
            "audio": key,
            "reference": sha(f),
            "count": len(notes),
            "scores": scores,
            "cents": float(z["cents"]),
        }


def summarize(entries):
    results = {}
    for family, names in GROUPS.items():
        values = {
            a: {
                r["id"]: float(np.mean([r["scores"][a + "_" + k]["f1"] for k in names]))
                for r in entries
            }
            for a in ARMS
        }
        diff = paired(values["tuned"], values["fixed"])
        results[family] = {"by_work": values, "paired": diff}
    return results


def grade():
    checked = verify()
    with ThreadPoolExecutor(5) as pool:
        entries = sorted(pool.map(grade_recording, checked.items()), key=lambda r: r["id"])
    if checked != verify():
        raise ValueError("Changed panel")
    totals = summarize(entries)
    for k, item in totals.items():
        d = item["paired"]
        print(
            k,
            *[round(np.mean(list(row.values())) * 100, 3) for row in item["by_work"].values()],
            d["wins"],
            d["losses"],
            d["interval"],
        )
    result = {"seal": sha(DEST / "seal.json"), "entries": entries, "totals": totals}
    target = DEST / "results.json"
    if target.exists() and json.loads(target.read_text()) != result:
        raise ValueError("Grades differ from first report")
    if not target.exists():
        dump(target, result)
    print("Results", sha(target))


if __name__ == "__main__":
    if not DEST.exists():
        predict()
    grade()
