"""Measure the cost of treating acoustic detail tones as written notes."""

import json

import numpy as np
import soundfile as sf
import torch

from orchestra.corpus import material
from orchestra.evidence import Event
from orchestra.grade import describe_reference

from .analysis import CACHE, OUT
from .benchmark import WAV, classify, summary
from .detail import refine
from .run import prepare


def main(split):
    torch.set_num_threads(3)
    records = json.loads((OUT / f"{split}.json").read_text())["per_file"]
    total = 0
    e0 = e1 = e2 = 0.0
    for path in material(split):
        case = CACHE / "bsed" / path.stem
        perf = dict(np.load(case / "performance.npz"))
        x = prepare(sf.read(WAV / (path.stem + ".wav"), dtype="float32", always_2d=True)[0])
        base = sf.read(case / "fit.wav", dtype="float32", always_2d=True)[0]
        enhanced, tones, _hist = refine(x, base, perf)
        e0 += np.sum(x**2, dtype=np.float64)
        e1 += np.sum((x - base) ** 2, dtype=np.float64)
        e2 += np.sum((x - enhanced) ** 2, dtype=np.float64)
        total += len(tones)
        extra = [Event(float(a), float(b), int(p), int(k), 0.5, 0.5) for a, b, p, k, *_ in tones]
        ev = [Event(**n) for n in json.loads((case / "events.json").read_text())]
        d = dict(np.load(path))
        records[path.stem]["extra"] = classify(
            describe_reference(path), sorted(ev + extra, key=lambda v: v.start), d
        )
    results = summary(records)
    results.update(detail_proposals=total, sample_nmse_before=e1 / e0, sample_nmse_after=e2 / e0)
    print(split, total, e1 / e0, e2 / e0, results["extra"], flush=True)
    (OUT / f"{split}-detail.json").write_text(
        json.dumps({"summary": results, "per_file": records}, indent=2)
    )


if __name__ == "__main__":
    for s in ("dev", "test"):
        main(s)
