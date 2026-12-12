"""Post-grade intervention on the oscillator frequencies, with an opposite-shift control."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.hammer.evidence import demodulate, features, pitches
from experiments.hammer.network import detect

from .bow_play import BANK
from .duet_data import CACHE, dump, rows, sha
from .external_duet_grade import paired, reference
from .hammer_external import models, verify
from .hammer_external_grade import metrics
from .hammer_fit import posterior
from .hammer_panel import DEST, ROOT
from .hammer_real import RESULT

OUT = RESULT.parent / "tuning"


def tuning(f):
    with np.load(f) as z:
        if str(z["sha256"]) != f.stem:
            raise ValueError("Unmatched audio")
        return float(z["tuning"][0])


def adjust(hz, training, current, direction):
    if direction not in (-1, 1) or not np.isfinite(training + current):
        raise ValueError("Invalid tuning")
    return hz * 2 ** ((current - training) * direction / 1200)


def run():
    panel = verify()
    originals, adapted = models()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    listeners = {
        **originals,
        **{k: (m, t["solo"]) for k, (m, t) in adapted.items() if "-scratch-" not in k},
    }
    for net, t in listeners.values():
        net.to(device, memory_format=torch.channels_last)
    with np.load(BANK) as bank:
        hz = pitches(dict(bank))
    base = float(np.median([tuning(CACHE / (r["sha256"] + ".npz")) for r in rows("train")]))
    OUT.mkdir(exist_ok=False)
    files = {}
    for key in sorted(panel):
        x, rate = sf.read(ROOT / "audio" / (key + ".wav"))
        here = tuning(ROOT / "features" / (key + ".npz"))
        results = {}
        for name, sign in [("tuned", 1), ("opposite", -1)]:
            z = demodulate(x, rate, adjust(hz, base, here, sign))
            phase, amp = [torch.from_numpy(features(z, k)).to(device) for k in (True, False)]
            for k, (net, t) in listeners.items():
                scores = posterior(net, amp if k == "amplitude" else phase)
                results[name + "_" + k] = detect(scores, t)
        path = OUT / (key + ".npz")
        np.savez_compressed(path, **results)
        files[key] = {"tuning": here, "predicted": sha(path)}
    dump(
        OUT / "seal.json",
        {
            "training_cents": base,
            "inputs": sha(DEST / "seal.json"),
            "code": sha(Path(__file__)),
            "files": files,
        },
    )


def grade():
    verify()
    study = json.loads((DEST / "results.json").read_text())
    lock = json.loads((OUT / "seal.json").read_text())
    if lock["inputs"] != study["seal"] or lock["code"] != sha(Path(__file__)):
        raise ValueError("Changed inputs")
    values = {}
    for r in study["entries"]:
        path = ROOT / "grading" / (r["id"] + ".csv")
        f = OUT / (r["key"] + ".npz")
        if sha(path) != r["reference"] or sha(f) != lock["files"][r["key"]]["predicted"]:
            raise ValueError("Changed reference or predictions")
        truth = reference(path)
        with np.load(f) as z:
            values[r["id"]] = {name: metrics(truth, z[name])["100"]["f1"] for name in z.files}
    from .hammer_external_grade import families

    result = {}
    for name, members in families().items():
        if "scratch" in name or name == "native" or name.endswith("_add"):
            continue

        def combine(method, group=members):
            return {
                k: float(np.mean([v[method + "_" + n] for n in group])) for k, v in values.items()
            }

        prior = study["overall"]["100"]["scores"][name]["by_work"]
        correct, wrong = combine("tuned"), combine("opposite")
        result[name] = {
            "fixed": prior,
            "tuned": correct,
            "opposite": wrong,
            "delta": paired(correct, prior),
        }
        print(
            name,
            *[round(np.mean(list(z.values())) * 100, 3) for z in (wrong, prior, correct)],
            result[name]["delta"]["wins"],
        )
    dump(
        OUT / "results.json",
        {
            "status": "post-grade development",
            "seal": sha(OUT / "seal.json"),
            "scores": result,
            "entries": values,
        },
    )


if __name__ == "__main__":
    if not OUT.exists():
        run()
    grade()
