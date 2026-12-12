"""Fit on historical training/development works, save clocks, then grade."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.conductor import Clock
from experiments.conductor.reader import predict, select

from .conductor_data import ROOT, check, dump, read, sha
from .conductor_grade import historical, labels, metrics, paired, target

OUT = Path("outputs/conductor")
FITS = ("learned", "no_phrase", "no_repeats")
ARMS = (*FITS, "prior", "one_path")


def relative_fit(x, y, groups, penalty=10):
    """Conditional logit with one normalized target distribution per clip."""
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.01)
    z = ((x - mean) / scale).clip(-5, 5)
    offsets = np.r_[0, np.cumsum(groups)]
    columns = np.repeat(np.arange(len(groups)), groups)
    y = y / np.add.reduceat(y, offsets[:-1])[columns]

    def objective(w):
        scores = z @ w
        logp = scores - np.maximum.reduceat(scores, offsets[:-1])[columns]
        logp -= np.log(np.add.reduceat(np.exp(logp), offsets[:-1]))[columns]
        loss = -logp @ y + 0.5 * penalty * (w @ w)
        gradient = z.T @ (np.exp(logp) - y) + penalty * w
        return loss, gradient

    fit = minimize(
        objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 300}
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return mean, scale, fit.x


def example(job):
    src, r = job
    bank, names, x, _, notes = read(src, r["sha256"])
    cut = x[:, names.index("cut")] > 0
    if not cut.any():
        return names, x[cut], np.array([]), {}
    truth = target(r)
    return names, x[cut], labels(bank, truth, notes)[cut], truth.sources


def code_digests():
    files = ("conductor_study", "conductor_grade", "conductor_duet")
    return {f: sha(Path("scripts") / (f + ".py")) for f in files}


def fit(src, dest, workers):
    state = check(src)
    held_out = {(r["corpus"], r["work"]) for r in state["panel"] if r["role"] == "test"}
    training = {}
    for r in state["panel"]:
        if r["role"] == "test":
            continue
        if (r["corpus"], r["work"]) in held_out:
            raise ValueError("Work overlap")
        training.setdefault(r["sha256"], r)
    dest.mkdir(parents=True, exist_ok=False)
    info = {"pool": sha(src / "manifest.json"), "labels": {}, "support": [], "models": {}}
    info["source"] = code_digests()
    xx, yy = [], []
    with ProcessPoolExecutor(workers) as executor:
        jobs = [(src, r) for r in training.values()]
        for key, (names, x, y, sources) in zip(training, executor.map(example, jobs), strict=True):
            info["labels"].update(sources)
            if y.sum() > 0:
                xx.append(x)
                yy.append(y)
                info["support"].append(key)
    print("Training", len(xx), "of", len(training), "recordings", flush=True)
    data, labels_all = np.vstack(xx), np.concatenate(yy)
    for arm in FITS:
        keep = np.ones(len(names), bool)
        if arm == "no_phrase":
            keep = np.array([not v.startswith(("entry_", "change_", "repeat_")) for v in names])
        if arm == "no_repeats":
            keep = np.array([not v.startswith("repeat_") for v in names])
        stats = relative_fit(data[:, keep], labels_all, list(map(len, yy)))
        mean, scale, weights = np.zeros(len(names)), np.ones(len(names)), np.zeros(len(names))
        mean[keep], scale[keep], weights[keep] = stats
        path = dest / (arm + ".npz")
        np.savez_compressed(
            path,
            features=names,
            mean=mean,
            scale=scale,
            weights=weights,
            without_repeats=arm in ("no_phrase", "no_repeats"),
            without_phrases=arm == "no_phrase",
        )
        info["models"][arm] = sha(path)
        print(arm, info["models"][arm], flush=True)
    dump(dest / "fit.json", info)


def run(job):
    src, dest, key = job
    bank, names, x, prior, _ = read(src, key)
    scores = {arm: predict(dest / (arm + ".npz"), names, x, prior) for arm in FITS}
    # Restrict the proposal bank to the joint pulse tracker, retaining
    # every grouping of that path. No access to reference positions.
    joint = np.array([c.source.startswith("joint") for c in bank])
    one = np.where(joint, scores["learned"], -1e6)
    scores.update(prior=prior, one_path=one if joint.any() else scores["learned"])
    path = dest / "predictions" / (key + ".json")
    result = {arm: [c.as_dict() for c in select(bank, values, 8)] for arm, values in scores.items()}
    dump(path, result)
    return sha(path)


def infer(src, dest, workers):
    state = check(src)
    settings = json.loads((dest / "fit.json").read_text())
    if settings["source"] != code_digests() or settings["pool"] != sha(src / "manifest.json"):
        raise ValueError("Changed pool")
    for arm, digest in settings["models"].items():
        if digest != sha(dest / (arm + ".npz")):
            raise ValueError("Changed model")
    records = {r["sha256"]: r for r in state["panel"] if r["role"] == "test"}
    (dest / "predictions").mkdir(exist_ok=False)
    jobs = [(src, dest, key) for key in records]
    with ProcessPoolExecutor(workers) as executor:
        files = dict(zip(records, executor.map(run, jobs), strict=True))
    dump(dest / "seal.json", {"fit": sha(dest / "fit.json"), "predictions": files})
    print("Predictions", sha(dest / "seal.json"), flush=True)


def grade_one(job):
    dest, r = job
    path = dest / "predictions" / (r["sha256"] + ".json")
    outputs = json.loads(path.read_text())
    truth = target(r)
    reference = historical(r)
    scores = {"historical": metrics(reference, truth)}
    for arm, options in outputs.items():
        choices = [Clock.from_dict(values) for values in options]
        scores[arm] = metrics(choices[0], truth)
        scores[arm]["in8"] = any(
            c.meters == truth.meters and np.array_equal(c.bars, truth.bars) for c in choices
        )
    return {
        **r,
        "scores": scores,
        "reference": truth.sources,
        "true_meters": truth.meters,
        "true_bars": truth.bars.tolist(),
    }


def aggregate(clips):
    by_work = defaultdict(list)
    for clip in clips:
        by_work[clip["work"]].append(clip)
    summary = {}
    for arm in ("historical", *ARMS):
        per_work = {
            work: {
                k: np.mean([item["scores"][arm][k] for item in group])
                for k in group[0]["scores"][arm]
            }
            for work, group in by_work.items()
        }
        pooled = {
            k: np.mean([item[k] for item in per_work.values()])
            for k in next(iter(per_work.values()))
        }
        summary[arm] = {"works": per_work, "macro": pooled}
    return summary


def grade(src, dest, workers):
    state = check(src)
    seal = json.loads((dest / "seal.json").read_text())
    if seal["fit"] != sha(dest / "fit.json"):
        raise ValueError("Changed fit")
    for key, digest in seal["predictions"].items():
        if sha(dest / "predictions" / (key + ".json")) != digest:
            raise ValueError("Changed prediction")
    jobs = [(dest, r) for r in state["panel"] if r["role"] == "test"]
    with ProcessPoolExecutor(workers) as executor:
        results = list(executor.map(grade_one, jobs))
    report = {"seal": sha(dest / "seal.json"), "clips": results, "paired": {}}
    for panel in ("quartet", "duet", "bsed"):
        group = [r for r in results if r["corpus"] == panel]
        report[panel] = aggregate(group)
        reference = report[panel]["historical"]["works"]
        selected = report[panel]["learned"]["works"]
        report["paired"][panel] = {
            k: paired({work: selected[work][k] - v[k] for work, v in reference.items()})
            for k in report[panel]["historical"]["macro"]
        }
        for arm, summary in report[panel].items():
            print(panel, arm, {k: round(float(v), 4) for k, v in summary["macro"].items()})
    dump(dest / "report.json", report)
    print("Report", sha(dest / "report.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "infer", "grade", "all"))
    parser.add_argument("--src", type=Path, default=ROOT / "bank")
    parser.add_argument("--dest", type=Path, default=OUT / "study")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for func in (fit, infer, grade):
        if args.step in ("all", func.__name__):
            func(args.src, args.dest, args.workers)
