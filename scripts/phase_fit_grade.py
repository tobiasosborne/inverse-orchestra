"""Grade three sealed tests separately. This module has no path into inference."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.phase_fit import METRICS
from experiments.phase_fit.events import DEFAULT, METHODS, PAST, PITCHES, SPAN
from experiments.provenance import begin_run, verify_run
from experiments.revision.candidates import Edit
from symphony.score import Score

from .chamber_data import DEVELOPMENT, panels, reference_files
from .chamber_metrics import grade_attacks
from .chamber_reference import load_reference
from .duet_data import dump
from .phase_fit_edit import OUT, SIDES, data
from .phase_fit_measure import FIXED, GRID, LEDGERS, PRIOR, RAW, _attack, sources
from .revision_grade import contrast, grade_score, intervention, summarize
from .revision_summary import resample
from .revision_train import labels

DEST = Path("outputs/phase-fit/grade")
CUTOFF = 0.01
SEED = 6251
DRAWS = 20000


def grid_labels(starts, events):
    """Distinguish a sounding pitch from one held across the entire experiment."""
    a = starts / DEFAULT.rate
    b = (starts + SPAN) / DEFAULT.rate
    t = (starts + PAST.slices[2].start + DEFAULT.hold * DEFAULT.rate // 2000) / DEFAULT.rate
    active = np.zeros((len(a), len(PITCHES)), bool)
    stable = np.zeros_like(active)
    absent = np.ones_like(active)
    for n in events:
        if n.pitch in PITCHES:
            j = n.pitch - PITCHES[0]
            active[:, j] |= (n.start <= t) & (t < n.end)
            stable[:, j] |= (n.start <= a) & (b <= n.end)
            absent[:, j] &= (n.end <= a) | (n.start >= b)
    return active, stable, absent


def rivals(stable, absent, step):
    rows, cols = np.nonzero(stable)
    r = np.tile(rows, 2)
    c = np.tile(cols, 2)
    q = np.r_[cols - step, cols + step]
    valid = (q >= 0) & (q < stable.shape[1])
    valid &= absent[r, q.clip(0, stable.shape[1] - 1)]
    return r[valid], c[valid], q[valid]


def wins(x, y):
    return float(np.mean((x > y) + 0.5 * (x == y)))


def grid_summary(blocks):
    active, stable, absent = (np.concatenate([x[i] for x in blocks]) for i in range(3))
    valid = active.any(axis=1)
    pairs = {n: rivals(stable, absent, d) for n, d in (("near", 1), ("octave", 12))}
    out = {
        "count": len(active),
        "nonempty": int(valid.sum()),
        "n_active": int(active.sum()),
        "stable": int(stable.sum()),
        "pairs": {k: len(v[0]) for k, v in pairs.items()},
        "scores": {},
    }
    for arm in blocks[0][3]:
        gains = np.concatenate([x[3][arm] for x in blocks])
        for j, k in enumerate(METRICS):
            g = gains[:, :, j]
            best = g.argmax(axis=1)
            stats = {
                "ap": average_precision_score(active.ravel(), g.ravel()),
                "top": active[np.arange(len(active)), best][valid].mean(),
                "median": np.median(g[stable]),
                "positive": np.mean(g[stable] > 0),
                "accepted": np.mean(g[stable] >= CUTOFF),
                "false": np.mean(g[absent] >= CUTOFF),
            }
            for name, (i, c, q) in pairs.items():
                stats[name] = wins(g[i, c], g[i, q])
                stats[name + "_false"] = np.mean(g[i, q] >= CUTOFF)
            out["scores"][arm + "_" + k] = stats
    return out


def edit_record(d):
    return Edit(**{**d, "indices": tuple(d["indices"]), "notes": tuple(map(_attack, d["notes"]))})


def controlled(rows, archive, score, truth):
    """Reproduce the previous masked-note eligibility after all predictions exist."""

    def same(note):
        return any(
            abs(note.start - n.start) <= 0.10000001
            and note.pitch == n.pitch
            and note.chair.section == n.chair.section
            for n in truth
        )

    masks = []
    for probe, result in zip(archive["probes"], rows["probes"], strict=True):
        notes = list(map(_attack, probe["notes"]))
        i = probe["roles"].index("positive")
        if not same(notes[i]):
            continue
        data = {
            "positive": i,
            "rivals": {
                k: j for j, k in enumerate(probe["roles"]) if k != "positive" and not same(notes[j])
            },
        }
        masks.append({**data, **result})

    edits = [edit_record(e) for e in archive["edits"]]
    change = intervention(score.attacks, truth, edits, False)
    add = []
    for key, trial in rows["adds"].items():
        j = int(key)
        values = {"prior": edits[j].prior, "old": archive["scores"][j]["improvement"]}
        for kind, ratios in trial.items():
            gains = np.subtract(*ratios)
            for name, v in zip(METRICS, gains, strict=True):
                values[kind + "_" + name] = v
        add.append({"label": change[j], "scores": values})
    pitch = []
    for row in rows["switches"]:
        ratios = np.asarray(row["scores"]["center"])
        for j, delta in zip(row["ids"], ratios[1] - ratios[2:], strict=True):
            pitch.append({"label": change[j], "scores": dict(zip(METRICS, delta, strict=True))})
    return {"masks": masks, "add": add, "pitch": pitch}


def mask_summary(items):
    result = {}
    for arm in items[0]["missing"]:
        for j, k in enumerate(METRICS):
            positives = []
            null = []
            restored = []
            decoys = []
            comp = defaultdict(list)
            for row in items:
                i = row["positive"]
                r = np.asarray(row["missing"][arm])[:, j]
                null.append(r[0])
                restored.append(r[1 + i])
                positives.append(r[0] - r[1 + i])
                for name, p in row["rivals"].items():
                    comp[name].append(r[1 + p] - r[1 + i])
                    if arm == "center" and name != "section":
                        a = np.asarray(row["intact"]["center"])[:, j]
                        decoys.append(a[0] - a[p + 1])
            summary = {
                name: [sum(float(u > 0) + 0.5 * (u == 0) for u in vals), len(vals)]
                for name, vals in comp.items()
            }
            summary.update(
                n=len(items),
                median_null=np.median(null),
                median_trial=np.median(restored),
                median_gain=np.median(positives),
                positive=np.mean(np.array(positives) > 0),
                accepted=np.mean(np.array(positives) >= CUTOFF),
            )
            if decoys:
                summary.update(
                    n_intact=len(decoys),
                    false=np.mean(np.array(decoys) >= CUTOFF),
                    auc=roc_auc_score(
                        np.r_[np.ones(len(items)), np.zeros(len(decoys))], positives + decoys
                    ),
                )
            result[arm + "_" + k] = summary
    return result


def clustered_ap(y, scores, work):
    codes, idx = np.unique(work, return_inverse=True)
    draw = np.random.default_rng(SEED).integers(len(codes), size=(DRAWS, len(codes)))
    w = np.eye(len(codes), dtype=np.int16)[draw].sum(axis=1)[:, idx]
    return {k: resample(y, np.asarray(v), w) for k, v in scores.items()}


def ranking(clips, name):
    records = [(r["work"], e) for r in clips for e in r["controlled"][name]]
    work, rows = zip(*records, strict=True)
    effect = np.array([v["label"] for v in rows])
    y = effect > 0
    metrics = {}
    scores = {k: [r["scores"][k] for r in rows] for k in rows[0]["scores"]}
    for k, s in scores.items():
        order = np.argsort(-np.array(s), kind="stable")
        metrics[k] = {
            "ap": average_precision_score(y, s),
            "auc": roc_auc_score(y, s),
            "top10": int(sum(effect[order[:10]])),
            "top20": int(sum(effect[order[:20]])),
        }
    result = {"count": len(y), "positive": sum(y), "scores": metrics}
    if name == "add":
        boot = clustered_ap(y, scores, work)
        result["signed_minus"] = {
            k: np.nanquantile(boot["center_signed"] - v, [0.025, 0.975]).tolist()
            for k, v in boot.items()
        }
    return result


def score_at(path, truth, cut):
    scores = grade_score(path, truth, cut)
    actual = replace(truth, attacks=tuple(n for n in truth.attacks if n.start < cut))
    notes = Score.load(path / "ledger.json").attacks if path else ()
    early = grade_attacks(tuple(n for n in notes if n.start < cut), actual)
    for k in ("pitch50", "pitch100", "section50", "section100", "desk100"):
        scores["early_" + k] = early[k]
    return scores


def assess(job):
    row, grid, fixed, raw, pred = job
    truth = load_reference(row, DEVELOPMENT, shift_controls=True)
    k = row["files"][0]["sha256"]
    original = LEDGERS / k / "unisons"
    score = Score.load(original / "ledger.json")
    archive = json.loads((PRIOR / "bank/trials" / k / "joint.json").read_text())
    measures = json.loads((fixed / k / "trials.json").read_text())
    observed = controlled(measures, archive, score, truth.attacks)
    with np.load(grid / k / "grid.npz", allow_pickle=False) as g:
        block = (*grid_labels(g["starts"], truth.attacks), {m: g[m] for m in g if m != "starts"})

    report = json.loads((pred / k / "report.json").read_text())
    cut = json.loads((raw / k / "late.json").read_text())["cut"]
    baseline = score_at(original, truth, cut)
    result = {
        "key": k,
        "work": row["work"],
        "sources": truth.diagnostics["sha256"],
        "controlled": observed,
        "grid": grid_summary([block]),
        "failures": [],
    }
    for side in SIDES:
        obs, _, _ = data(raw / k, side)
        label = labels(obs, truth.attacks)
        info = report[side]
        choices = info["actions"]
        offered = info["offer"]
        edits = [Edit("add", (), (_attack(obs[i]),), 0, 0, 0, False, 0, 0) for i in offered]
        benefit = intervention(score.attacks, truth.attacks, edits, False)
        done = {"base": baseline}
        values = {"base": baseline}
        for name, value in choices.items():
            path = value["path"]
            if path not in done:
                if "failure" in value:
                    result["failures"].append(path)
                done[path] = score_at(None if "failure" in value else pred / k / path, truth, cut)
            values[name] = done[path]
        result[side] = {
            "scores": values,
            "labels": label.tolist(),
            "extra": [n["source"] < 0 for n in obs],
            "offered_true": benefit,
            "probabilities": info["scores"],
            "offer": offered,
            "actions": choices,
        }
    return result, block


def summary(clips, side):
    measurements = [{"scores": r[side]["scores"], "work": r["work"]} for r in clips]
    arms = measurements[0]["scores"]
    metrics = [side + "_" + k for k in ("pitch50", "pitch100", "section50", "section100")]
    metrics.extend(
        [
            "pitch100",
            "section100",
            "nominal_absolute_section_onset",
            "nominal_absolute_section_span",
        ]
    )
    scores = {name: {k: summarize(measurements, name, k) for k in metrics} for name in arms}
    counts = {}
    for name in arms:
        if name == "base":
            continue
        selected = [r[side]["actions"][name] for r in clips]
        alt = "mix_signed" if name.startswith("mix_") else "signed"
        anchor = [r[side]["actions"][alt] for r in clips]
        for x, y in zip(selected, anchor, strict=True):
            if len(x["add"]) != len(y["add"]) or len(x["drop"]) != len(y["drop"]):
                raise ValueError("Unmatched budget")
        counts[name] = {k: sum(len(x[k]) for x in selected) for k in ("add", "drop")}
        counts[name]["shared_add"] = sum(
            len(set(a["add"]) & set(b["add"])) for a, b in zip(selected, anchor, strict=True)
        )
    paired = {}
    for a, b in (
        ("signed", "base"),
        ("signed", "detector"),
        ("signed", "blind"),
        ("signed", "magnitude"),
        ("both", "blind"),
        ("both", "sham"),
        ("mix_signed", "mix_detector"),
    ):
        paired[a + "-" + b] = {k: contrast(scores[a][k], scores[b][k]) for k in metrics}

    offers = np.concatenate([r[side]["offered_true"] for r in clips])
    truth = np.concatenate([r[side]["labels"] for r in clips])
    extra = np.concatenate([r[side]["extra"] for r in clips])
    work = np.concatenate([[r["work"]] * len(r[side]["offer"]) for r in clips])
    activate = {}
    quality = {}
    for method in METHODS:
        p = np.concatenate([r[side]["probabilities"][method] for r in clips])
        p = p.clip(1e-10, 1 - 1e-10)
        offered = np.concatenate(
            [
                np.array(r[side]["probabilities"][method])[np.array(r[side]["offer"], dtype=int)]
                for r in clips
            ]
        )
        activate[method] = offered
        loss = -(truth * np.log(p) + (1 - truth) * np.log(1 - p))
        quality[method] = {
            "ap": average_precision_score(offers, offered),
            "extra_ap": average_precision_score(truth[extra], p[extra]),
            "log_loss": loss.mean(),
            "extra_log_loss": loss[extra].mean(),
        }
    boot = clustered_ap(offers, activate, work)
    intervals = {
        k: np.nanquantile(boot["signed"] - v, [0.025, 0.975]).tolist() for k, v in boot.items()
    }
    return {
        "metrics": scores,
        "counts": counts,
        "paired": paired,
        "quality": quality,
        "eligible": len(offers),
        "helpful": int(sum(offers)),
        "supplemental": int(sum(extra)),
        "ap_signed_minus": intervals,
    }


def grid_comparison(clips):
    comparisons = {}
    for lhs, rhs in (
        ("center_signed", "center_blind"),
        ("center_signed", "center_magnitude"),
        ("center_signed", "steady_signed"),
        ("center_signed", "past_signed"),
    ):

        def aggregate(method, k):
            works = defaultdict(list)
            for x in clips:
                works[x["work"]].append(x["grid"]["scores"][method][k])
            return {"works": {w: np.mean(v) for w, v in works.items()}}

        comparisons[lhs + "-" + rhs] = {
            k: contrast(aggregate(lhs, k), aggregate(rhs, k))
            for k in ("ap", "top", "near", "octave", "accepted")
        }
    return comparisons


def run(args):
    targets = (
        (args.grid, args.grid_seal),
        (args.fixed, args.fixed_seal),
        (args.raw, args.raw_seal),
        (args.edits, args.edit_seal),
    )
    files = []
    for path, sha in targets:
        outputs = verify_run(Path.cwd(), path, sha)
        files.extend([*map(Path, outputs), path / "seal.json"])
    if json.loads((args.edits / "freeze.json").read_text())["settings"]["raw"] != args.raw_seal:
        raise ValueError("Mismatched signals")
    rows = panels()["dev"]
    files.extend((PRIOR / "bank/trials" / r["files"][0]["sha256"] / "joint.json") for r in rows)
    files.extend(
        [
            *sources(),
            *(
                Path("scripts") / (n + ".py")
                for n in (
                    "phase_fit_grade",
                    "phase_fit_edit",
                    "revision_grade",
                    "revision_summary",
                    "revision_train",
                    "chamber_metrics",
                    "chamber_reference",
                    "beethoven_grade",
                )
            ),
            *(p for r in rows for p in reference_files(r, DEVELOPMENT)),
        ]
    )
    dest = args.dest
    intent = begin_run(
        Path.cwd(),
        dest,
        inputs=files,
        outputs=[dest / "report.json"],
        settings={
            "receipts": {str(p): h for p, h in targets},
            "seed": SEED,
            "draws": DRAWS,
            "gain_cutoff": CUTOFF,
            "panel": "exposed development",
        },
    )
    jobs = [(r, *(p / "predictions" for p, _ in targets)) for r in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        clips, blocks = zip(*pool.map(assess, jobs), strict=True)
    report = {
        "grid": grid_summary(blocks),
        "comparison": grid_comparison(clips),
        "forced": mask_summary([m for r in clips for m in r["controlled"]["masks"]]),
        "add": ranking(clips, "add"),
        "pitch": ranking(clips, "pitch"),
        "clips": clips,
        **{side: summary(clips, side) for side in SIDES},
    }
    dump(dest / "report.json", report)
    seal = intent.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Grades", seal)
    for arm in (
        "center_signed",
        "center_complex",
        "center_magnitude",
        "center_blind",
        "steady_signed",
        "past_signed",
        "shift_signed",
    ):
        print(arm, report["grid"]["scores"][arm])
    for side in SIDES:
        part = report[side]
        for k, r in part["metrics"].items():
            print(side, k, *[round(x["macro"] * 100, 3) for x in r.values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("grid", GRID), ("fixed", FIXED), ("raw", RAW), ("edits", OUT)):
        parser.add_argument("--" + name, type=Path, default=default)
    for name in ("grid", "fixed", "raw", "edit"):
        parser.add_argument("--" + name + "-seal", required=True)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    run(parser.parse_args())
