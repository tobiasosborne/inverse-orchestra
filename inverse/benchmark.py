"""Re-run the same inverse problem on the small real BSED passages.
Annotations are opened after fitting and used only to grade the events.
"""

import json

import numpy as np
import soundfile as sf
import torch

from experiments.probe import WAV
from orchestra.corpus import material
from orchestra.evidence import events
from orchestra.grade import counts, describe_reference, rendered, summarize
from orchestra.notation import arrange
from orchestra.parts import PERC
from orchestra.pulse import make_grid

from .analysis import CACHE, OUT, fit
from .run import blocks, fold, prepare, render_block


def classify(ref, ev, d):
    basic = np.array([(e.start, e.end, e.pitch, e.part) for e in ev if e.part != PERC]).reshape(
        -1, 4
    )
    if not ev:
        return {}
    scored = rendered(arrange(ev, make_grid(d["beat"], ev), d["env"]))
    return {
        "pitch50": counts(ref, basic, tol=0.05, section=False).tolist(),
        "pitch100": counts(ref, basic, section=False).tolist(),
        "section": counts(ref, basic).tolist(),
        "release": counts(ref, basic, offset=True).tolist(),
        "engraved": counts(ref, scored).tolist(),
        "written": counts(ref, scored, written=True).tolist(),
    }


def trial(path, w):
    d = dict(np.load(path))
    original = events(d, w)
    x, sr = sf.read(WAV / (path.stem + ".wav"), dtype="float32", always_2d=True)
    x = prepare(x)
    perf, stats, edited = fit(x, sr, d)
    audio = []
    recon = np.empty_like(x)
    selection = []
    for lo, hi in blocks(len(x)):
        history, buf = render_block(perf, lo, hi, x[lo:hi], 24, None)
        fold(recon, buf["fit"], lo, hi)
        audio.append(
            {key: history[key][-1] for key in ("fixed", "edited")}
            | {"choice": history["choice"], "energy": history["energy"]}
        )
        for e in original if history["choice"] == "fixed" else edited:
            if (not lo or e.start * sr >= lo + 4096) and (hi == len(x) or e.start * sr < hi - 4096):
                selection.append(e)
    ref = describe_reference(path)
    out = {
        name: classify(ref, seq, d)
        for name, seq in [("original", original), ("edited", edited), ("selected", selection)]
    }
    out["audio"] = audio
    out["search"] = stats
    # Retain signal-only inputs for the next pursuit experiment.
    dest = CACHE / "bsed" / path.stem
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "performance.npz", **perf)
    sf.write(dest / "fit.wav", recon, sr, subtype="FLOAT")
    (dest / "events.json").write_text(json.dumps([e.__dict__ for e in selection]))
    return out


def summary(out):
    result = {}
    for name in ("original", "edited", "selected", "extra"):
        if name not in next(iter(out.values())):
            continue
        result[name] = {
            k: summarize(np.sum([x[name][k] for x in out.values()], 0))
            for k in next(iter(out.values()))[name]
        }
    blocks = [b for row in out.values() for b in row["audio"]]
    for name in ("fixed", "edited"):
        result[name + "_audio"] = np.average(
            [z[name] for z in blocks], axis=0, weights=[z["energy"] for z in blocks]
        ).tolist()
    result["blocks"] = len(blocks)
    result["edited_wins"] = sum(z["choice"] == "edited" for z in blocks)
    return result


def main():
    torch.set_num_threads(3)
    w = dict(np.load("weights/sections.npz"))
    for split in ("dev", "test"):
        rows = {}
        for path in material(split):
            rows[path.stem] = trial(path, w)
            print(split, len(rows), path.stem, flush=True)
        stats = summary(rows)
        print(json.dumps(stats), flush=True)
        (OUT / f"{split}.json").write_text(
            json.dumps({"summary": stats, "per_file": rows}, indent=2)
        )


if __name__ == "__main__":
    main()
