"""Score full clock paths on the previously exposed duets and BSED development excerpts."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.longform import analyze
from orchestra.corpus import material

from . import duet_data
from .conductor_data import audio, dump, sha, verify

OUT = Path("outputs/longform/development")


def panel():
    for role in ("dev", "test"):
        for r in duet_data.rows(role):
            yield dict(r, corpus="duet", work=r["id"], role=role)
    for f in material("dev"):
        with np.load(f) as d:
            yield {
                "corpus": "bsed",
                "role": "dev",
                "sha256": str(d["sha256"]),
                "work": f.stem.split("_")[0],
                "id": f.stem,
            }


def run(job):
    dest, r = job
    evidence = verify(r)
    d, notes = audio(r)
    start = time.monotonic()
    try:
        clocks, info = analyze(d, notes)
        prediction = {"clocks": [c.as_dict() for c in clocks], "evidence": info}
    except Exception as exc:  # noqa: BLE001 - all failed attempts retained
        prediction = {"failure": repr(exc)}
    path = dest / "predictions" / (r["sha256"] + ".json")
    dump(path, prediction)
    return dict(r, inputs=evidence, seconds=time.monotonic() - start, prediction=sha(path))


def infer(dest, workers):
    dest.mkdir(exist_ok=False, parents=True)
    jobs = [(dest, r) for r in panel()]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(run, jobs))
    dump(dest / "seal.json", {"records": results})
    print("Predictions", sha(dest / "seal.json"), flush=True)


def grade(dest):
    from experiments.conductor import Clock

    from .conductor_grade import historical, metrics, target

    seal = json.loads((dest / "seal.json").read_text())
    for r in seal["records"]:
        key = r["sha256"]
        path = dest / "predictions" / (key + ".json")
        if sha(path) != r["prediction"]:
            raise ValueError("Changed prediction")
        prediction = json.loads(path.read_text())
        truth = target(r)
        r["historical"] = metrics(historical(r), truth)
        r["reference"] = truth.sources
        if "failure" in prediction:
            r["failure"] = prediction["failure"]
            r["selected"] = {name: 0 for name in r["historical"]}
        else:
            c = Clock.from_dict(prediction["clocks"][0])
            r["selected"] = metrics(c, truth)
            r["choices"] = [len(c.meters), list(c.meters[0]), c.pickup]
            if truth.down is not None:
                est = c.downbeats
                # Preserve the ordinal number of each downbeat. Penalize
                # missing or inserted bars at every later position.
                for arm, values in (("historical", historical(r).downbeats), ("selected", est)):
                    m = min(len(values), len(truth.down))
                    r[arm]["indexed"] = np.sum(abs(values[:m] - truth.down[:m]) <= 0.07) / max(
                        len(truth.down), len(values), 1
                    )
    groups = {}
    for corpus, role in (("duet", "dev"), ("duet", "test"), ("bsed", "dev")):
        rows = [v for v in seal["records"] if v["corpus"] == corpus and v["role"] == role]
        label = f"{corpus}-{role}"
        groups[label] = {}
        for arm in ("historical", "selected"):
            result = {k: np.mean([r[arm].get(k, 0) for r in rows]) for k in rows[0][arm]}
            groups[label][arm] = result
            print(label, arm, {k: round(float(v), 3) for k, v in result.items()})
    dump(
        dest / "report.json",
        {"seal": sha(dest / "seal.json"), "records": seal["records"], "summary": groups},
    )
    print("Report", sha(dest / "report.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    infer(args.dest, args.workers)
    grade(args.dest)
