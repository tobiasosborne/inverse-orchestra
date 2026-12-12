"""Work-grouped development diagnosis of same-pitch waveform evidence."""

import argparse
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.beating import NAMES
from experiments.provenance import begin_run, verify_run

from .beating_observe import development
from .chamber_data import DEVELOPMENT, reference_files
from .chamber_reference import load_reference
from .duet_data import dump
from .duet_metrics import pair
from .external_duet_grade import paired

TOL = 0.075 + 1e-8
LOCAL = (1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 24, 25, 26, 27)


def _events(attacks):
    """Collapse simultaneous players once. Never chain expected attacks across time."""
    groups = []
    for note in sorted(attacks, key=lambda a: (a.pitch, a.start, a.chair)):
        if (
            not groups
            or groups[-1][0].pitch != note.pitch
            or note.start - groups[-1][0].start > TOL
            or any(n.chair == note.chair or n.end <= note.start for n in groups[-1])
        ):
            groups.append([])
        groups[-1].append(note)
    return groups


def labels(notes, attacks):
    groups = _events(attacks)
    # First target: a one-to-one assignment of observations to sounding events.
    # Require proximity to every member, not only to a cluster's mean onset.
    hit = np.zeros(len(notes), bool)
    double = np.zeros(len(notes), bool)
    for pitch in np.unique(notes[:, 2]):
        active = [g for g in groups if g[0].pitch == pitch]
        if not active:
            continue
        ix = np.flatnonzero(notes[:, 2] == pitch)
        delta = [abs(notes[ix, 0, None] - np.array([a.start for a in g])[None, :]) for g in active]
        cost = np.column_stack([np.where(z.max(axis=1) <= TOL, z.mean(axis=1), 1e6) for z in delta])
        i, j = linear_sum_assignment(cost)
        for k, r in zip(i, j, strict=True):
            if cost[k, r] <= TOL:
                hit[ix[k]] = True
                double[ix[k]] = len(active[r]) > 1
    # Second target: is a second player still unaccounted for after matching
    # individual attacks? A pair already covered by two observations needs no edit.
    missing = np.zeros(len(notes), bool)
    if len(notes) and len(attacks):
        truth = np.array([(a.start, a.end, a.pitch) for a in attacks])
        ref, obs = pair(truth, notes, tol=0.075, player=False).T
        unused = np.setdiff1d(np.arange(len(attacks)), ref)
        if len(unused) and len(obs):
            cost = abs(notes[obs, 0, None] - truth[unused, 0])
            valid = (notes[obs, 2, None] == truth[unused, 2]) & (cost <= TOL)
            for i, j in zip(*np.nonzero(valid), strict=True):
                a, b = attacks[ref[i]], attacks[unused[j]]
                valid[i, j] = (
                    a.chair != b.chair
                    and abs(a.start - b.start) <= TOL
                    and max(a.start, b.start) < min(a.end, b.end)
                )
            i, j = linear_sum_assignment(np.where(valid, cost, 1e6))
            missing[obs[i[valid[i, j]]]] = True
    return hit, double, missing, sum(len(g) > 1 for g in groups)


@dataclass(frozen=True)
class Panel:
    work: np.ndarray
    key: np.ndarray
    pitch_length: np.ndarray
    fine: np.ndarray
    coarse: np.ndarray
    hit: np.ndarray
    unison: np.ndarray
    missing: np.ndarray
    possible: int


def data(root):
    batches = []
    possible = 0
    for row in development():
        path = root / (row["files"][0]["sha256"] + ".npz")
        with np.load(path) as d:
            if tuple(d["names"]) != NAMES:
                raise ValueError("Unexpected acoustic columns")
            notes, x, local = d["notes"], d["x"], d["local"]
        truth = load_reference(row, DEVELOPMENT)
        hit, unison, missing, count = labels(notes, truth.attacks)
        possible += count
        pitch_length = np.column_stack((notes[:, 2], np.log(notes[:, 1] - notes[:, 0])))
        batches.append(
            (
                np.repeat(row["work"], len(x)),
                np.repeat(row["id"], len(x)),
                pitch_length,
                x,
                local[:, LOCAL],
                hit,
                unison,
                missing,
            )
        )
    return Panel(*(np.concatenate(v) for v in zip(*batches, strict=True)), possible)


def fit(x, y, work):
    """Equal total training weight for each work, including all its arrangements."""
    names, idx, count = np.unique(work, return_inverse=True, return_counts=True)
    w = len(y) / (len(names) * count[idx])
    center = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=w)).clip(1e-6)
    model = LogisticRegression(alpha=25.0, max_iter=400, tol=1e-7)
    model.fit((x - center) / scale, y, sample_weight=w)
    weights = model.coef_[0] / scale
    return np.r_[weights, model.intercept_[0] - center @ weights]


def operating_point(y, p):
    """Highest threshold attaining maximum F1. Never separate tied probabilities."""
    order = np.argsort(-p)
    last = np.r_[np.diff(p[order]) != 0, True]
    f = 2 * np.cumsum(y[order]) / (y.sum() + np.arange(1, len(y) + 1))
    return p[order[last]][f[last].argmax()]


def cross_fit(x, y, work):
    """Thresholds for each outer work use predictions from inner held-out works."""
    groups = np.unique(work)
    mask = groups[:, None] == work
    scores = np.zeros(len(y))
    threshold = np.zeros(len(y))
    # One fit suffices for both directions of a pair of omitted works.
    inner = np.zeros((len(groups), len(y)))
    for i, test in enumerate(mask):
        w = fit(x[~test], y[~test], work[~test])
        scores[test] = expit(x[test] @ w[:-1] + w[-1])
        for j in range(i):
            train = ~(test | mask[j])
            w = fit(x[train], y[train], work[train])
            inner[i, mask[j]] = expit(x[mask[j]] @ w[:-1] + w[-1])
            inner[j, test] = expit(x[test] @ w[:-1] + w[-1])
    for i, test in enumerate(mask):
        threshold[test] = operating_point(y[~test], inner[i, ~test])
    return scores, threshold


def relative(x, keys):
    """Unsupervised calibration over all proposals within each mixture."""
    out = np.empty_like(x)
    for k in np.unique(keys):
        idx = keys == k
        sample = x[idx]
        out[idx] = (sample - np.median(sample, axis=0)) / np.maximum(2e-6, sample.std(axis=0))
    return out


def shuffle(panel, seed):
    """Exchange entire rows within recording, pitch and sounding-duration bins."""
    rng = np.random.default_rng(seed)
    perm = np.arange(len(panel.key))
    for k in np.unique(panel.key):
        index = np.flatnonzero(panel.key == k)
        x = panel.pitch_length[index]
        cut = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
        b = np.searchsorted(cut[:, 0], x[:, 0]) * 4 + np.searchsorted(cut[:, 1], x[:, 1])
        for band in np.unique(b):
            rows = index[b == band]
            perm[rows] = rng.permutation(rows)
    return perm


def features(panel):
    c = relative(panel.coarse, panel.key)
    f = relative(panel.fine, panel.key)
    # Both the line and envelope summaries use common pitch compensation.
    return {
        "pitch_length": relative(panel.pitch_length, panel.key),
        "local_raw": panel.coarse,
        "wave_raw": panel.fine,
        "both_raw": np.c_[panel.coarse, panel.fine],
        "local": c,
        "wave": f,
        "local_motion": np.c_[c, f[:, :13], f[:, 23:28]],
        "local_lines": np.c_[c, f[:, 13:23], f[:, 28:]],
        "shuffled": np.c_[c, f[shuffle(panel, 921)]],
        "both": np.c_[c, f],
    }


def count(y, p, threshold):
    decision = p >= threshold
    correct = int(y[decision].sum())
    n = int(decision.sum())
    r = int(y.sum())
    return {
        "correct": correct,
        "called": n,
        "target": r,
        "rows": len(y),
        "precision": correct / max(n, 1),
        "recall": correct / max(r, 1),
        "f1": 2 * correct / max(1, n + r),
        "ap": average_precision_score(y, p) if r else None,
        "auc": roc_auc_score(y, p) if 0 < r < len(y) else None,
    }


def evaluate(job):
    method, target, x, y, work = job
    scores, threshold = cross_fit(x, y, work)
    grouped = {}
    for name in np.unique(work):
        ix = work == name
        grouped[str(name)] = count(y[ix], scores[ix], threshold[ix]) | {
            "threshold": threshold[ix][0]
        }
    report = count(y, scores, threshold)
    report["macro_ap"] = np.mean([g["ap"] for g in grouped.values() if g["target"]])
    report["work"] = grouped
    return (
        method,
        target,
        scores,
        threshold,
        report,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def run(root, seal, out, workers):
    paths = verify_run(Path.cwd(), root, seal)
    inputs = [
        *paths,
        root / "seal.json",
        root / "freeze.json",
        Path(__file__),
        *(
            Path("scripts") / (stem + ".py")
            for stem in (
                "chamber_data",
                "chamber_reference",
                "external_duet_grade",
                "duet_metrics",
                "beating_observe",
            )
        ),
    ]
    for row in development():
        inputs.extend(reference_files(row, DEVELOPMENT))
    files = ("predictions.npz", "model.json", "scores.json", "resources.json")
    spec = begin_run(
        Path.cwd(),
        out,
        inputs=inputs,
        outputs=[out / k for k in files],
        settings={
            "status": "development",
            "features": seal,
            "groups": "work",
            "workers": workers,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    start = time.monotonic()
    panel = data(root)
    matrices = features(panel)
    tasks = {"unison": panel.unison, "missing": panel.missing}
    jobs = [
        (method, target, x, y, panel.work)
        for method, x in matrices.items()
        for target, y in tasks.items()
    ]
    stats = {target: {} for target in tasks}
    predictions = {"work": panel.work, "key": panel.key, **tasks}
    peak = 0
    with ProcessPoolExecutor(workers) as pool:
        for name, target, scores, threshold, result, rss in pool.map(evaluate, jobs):
            peak = max(peak, rss)
            predictions[f"{target}_{name}"] = np.column_stack((scores, threshold))
            stats[target][name] = result
            print(
                name,
                target,
                *(round(result[k], 4) for k in ("ap", "macro_ap", "auc", "f1")),
                flush=True,
            )
    for key in tasks:

        def aps(method, key=key):
            return {k: v["ap"] for k, v in stats[key][method]["work"].items() if v["target"]}

        stats[key]["paired"] = paired(aps("both"), aps("local"))
    stats["available"] = {"annotated_groups": panel.possible, "matched": int(panel.hit.sum())}
    # The synthetic transfer check uses one natural-audio-only fit. This
    # coefficient vector is never used for the work-held-out results.
    model = fit(panel.fine, panel.unison, panel.work)
    threshold = operating_point(panel.unison, predictions["unison_wave_raw"][:, 0])
    dump(
        out / "model.json",
        {"columns": NAMES, "weights": model.tolist(), "threshold": float(threshold)},
    )
    dump(out / "scores.json", stats)
    np.savez_compressed(out / "predictions.npz", **predictions)
    dump(out / "resources.json", {"seconds": time.monotonic() - start, "peak_worker_kib": peak})
    digest = spec.seal()
    verify_run(Path.cwd(), out, digest)
    print("Development seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = p.parse_args()
    run(args.root, args.seal, args.out, args.workers)
