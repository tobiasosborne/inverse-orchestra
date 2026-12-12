"""Exploratory results, retaining per-passage counts for paired resampling."""

import json

import numpy as np

from orchestra.corpus import material
from orchestra.evidence import decode_events, features
from orchestra.grade import counts, describe_reference, rendered, summarize
from orchestra.notation import arrange
from orchestra.parts import PERC
from orchestra.pulse import make_grid
from orchestra.train import targets

from .bounds import CACHE, OUT
from .external import paths
from .external import reference as external_ref
from .fusion import SYNTH, VARIANTS, load, scores
from .simulator import SEED


def per_pitch(ref, pred, **kwargs):
    # The assignment graph has no cross-pitch edges.
    return np.sum(
        [
            counts(ref[ref[:, 2] == p], pred[pred[:, 2] == p], **kwargs)
            for p in np.union1d(ref[:, 2], pred[:, 2])
        ],
        axis=0,
    )


def candidate_stats(y, score):
    ok = y.sum(1) > 0
    hit = y[np.arange(len(y)), score.argmax(1)]
    single = y.sum(1) == 1
    return {
        "correct": int(hit[ok].sum()),
        "total": int(ok.sum()),
        "single_correct": int(hit[single].sum()),
        "single_total": int(single.sum()),
        "by_class_correct": (hit[single, None] * y[single]).sum(0).astype(int).tolist(),
        "by_class_total": y[single].sum(0).astype(int).tolist(),
    }


def report_one(path, heads, external):
    d = dict(np.load(path))
    f = dict(np.load(CACHE / "probes" / path.name))
    base = features(d)
    ref = external_ref(path) if external else describe_reference(path)
    y = targets(d["meta"], ref[:, :4])[:, 1:]
    out = {"events": {}, "isolated": {}}
    for seed, values in enumerate(
        [f]
        if external
        else [f] + [dict(np.load(CACHE / str(s) / path.name)) for s in (SEED + 1, SEED + 2)]
    ):
        out["isolated"][str(SEED + seed)] = {
            name: candidate_stats(y, values[name]) for name in SYNTH
        }
    for name, wt in heads.items():
        pr, post = scores(d, f, wt, name, base)
        if name == "original":
            out["top1_original"] = candidate_stats(y, post[:, :12])
        ev = decode_events(d, pr, post)
        est = np.array([(e.start, e.end, e.pitch, e.part) for e in ev if e.part != PERC]).reshape(
            -1, 4
        )
        t = {
            "section": per_pitch(ref, est).tolist(),
            "pitch": per_pitch(ref, est, section=False).tolist(),
        }
        if not external:
            grid = make_grid(d["beat"], ev)
            score = arrange(ev, grid, d["env"])
            notation = rendered(score)
            t["engraved"] = counts(ref, notation).tolist()
            t["written"] = counts(ref, notation, written=True).tolist()
        out["events"][name] = t
    return out


def top1(records):
    seeds = list(records[0]["isolated"])
    result = {}
    for name in SYNTH + ["original"]:
        vals = []
        for seed in seeds:
            cases = [
                r["isolated"][seed][name] if name != "original" else r["top1_original"]
                for r in records
            ]
            z = {k: np.sum([r[k] for r in cases], axis=0) for k in cases[0]}
            valid = z["by_class_total"] > 0
            vals.append(
                {
                    "accuracy": z["correct"] / z["total"],
                    "n": int(z["total"]),
                    "single_accuracy": z["single_correct"] / z["single_total"],
                    "n_single": int(z["single_total"]),
                    "single_macro": float(
                        (z["by_class_correct"][valid] / z["by_class_total"][valid]).mean()
                    ),
                }
            )
        result[name] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        result[name]["seeds"] = [float(v["accuracy"]) for v in vals]
    return result


def summarize_set(records, external):
    group = {}
    for key, r in records.items():
        group.setdefault(key if external else key[:7], []).append(r)
    first = next(iter(records.values()))["events"]
    summary = {
        "isolated": top1(list(records.values())),
        "events": {},
        "by_passage": {},
        "effects": {},
    }
    rng = np.random.default_rng(90731)
    draws = rng.integers(len(group), size=(10000, len(group)))

    def f1(c):
        return 2 * c[..., 0] / (c[..., 1] + c[..., 2]).clip(min=1)

    for name in first:
        pooled = summary["events"][name] = {}
        for metric in first[name]:
            tallies = np.array([r["events"][name][metric] for r in records.values()])
            pooled[metric] = summarize(tallies.sum(0))
    for label, rows in group.items():
        summary["by_passage"][label] = {
            name: summarize(np.sum([r["events"][name]["section"] for r in rows], 0))["f1"]
            for name in first
        }
    for a, b in [
        ("two", "one"),
        ("noise", "two"),
        ("room", "noise"),
        ("other", "room"),
        ("self", "other"),
    ]:
        iso = []
        for rows in group.values():
            seeds = list(rows[0]["isolated"])
            n = sum(r["isolated"][seeds[0]][a]["total"] for r in rows)
            gain = sum(
                r["isolated"][seed][a]["correct"] - r["isolated"][seed][b]["correct"]
                for seed in seeds
                for r in rows
            ) / len(seeds)
            iso.append([gain, n])
        t = np.array(iso)
        dist = t[draws].sum(1)
        summary["effects"]["top1_" + a + "-" + b] = {
            "delta": t[:, 0].sum() / t[:, 1].sum(),
            "passages_won": int((t[:, 0] > 0).sum()),
            "interval": np.quantile(dist[:, 0] / dist[:, 1], [0.025, 0.975]).tolist(),
        }
    for a, b in [(k, "control") for k in VARIANTS[1:]] + [
        ("self", "other"),
        ("combined", "original"),
    ]:
        for metric in first[a]:

            def totals(k, metric=metric):
                return np.array(
                    [np.sum([r["events"][k][metric] for r in rows], 0) for rows in group.values()]
                )

            ta, tb = totals(a), totals(b)
            diff = f1(ta[draws].sum(1)) - f1(tb[draws].sum(1))
            summary["effects"][metric + "_" + a + "-" + b] = {
                "delta": float(f1(ta.sum(0)) - f1(tb.sum(0))),
                "interval": np.quantile(diff, [0.025, 0.975]).tolist(),
                "passages_won": int((f1(ta) > f1(tb)).sum()),
            }
    return summary


def run(split):
    external = split == "external"
    heads = {k: load(k) for k in ["original"] + VARIANTS}
    cases = paths() if external else material(split)
    rows = {p.stem: report_one(p, heads, external) for p in cases}
    res = summarize_set(rows, external)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{split}.json").write_text(json.dumps(res, indent=2))
    (OUT / f"{split}-counts.json").write_text(json.dumps(rows, indent=2))
    print(split)
    for k, v in res["isolated"].items():
        print(
            k,
            *[round(x, 4) for x in v["seeds"]],
            round(v["accuracy"], 4),
            round(v["single_macro"], 4),
        )
    for k, v in res["events"].items():
        print(k, {m: round(d["f1"], 4) for m, d in v.items()})
    return res


if __name__ == "__main__":
    import sys

    for split in sys.argv[1:] or ["dev", "test", "external"]:
        run(split)
