"""Verify the frozen priors before any access to evaluation labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.provenance import file_manifest, verify_run
from orchestra.corpus import ANNOTATIONS, material, reference
from orchestra.evidence import decode_events
from orchestra.grade import counts, summarize
from orchestra.parts import PERC
from orchestra.train import targets


def top(y, scores, base):
    actual = np.nonzero(y.sum(axis=1))[0]
    z = y[actual]
    rank = np.argsort(-scores[actual], kind="stable")[:, :2]
    assigned = np.take_along_axis(z, rank, axis=1)
    first = assigned[:, 0]
    both = assigned.sum(axis=1) == 2
    solo = z.sum(axis=1) == 1
    original = base[actual].argmax(axis=1)
    earlier = z[np.arange(len(z)), original]
    return np.array(
        [
            len(z),
            first.sum(),
            solo.sum(),
            first[solo].sum(),
            both.sum(),
            (rank[:, 0] != original).sum(),
            (first > earlier).sum(),
            (first < earlier).sum(),
        ],
        int,
    )


def grade_file(path, frozen, settings):
    with np.load(path) as a, np.load(frozen) as b:
        d = {k: a[k] for k in ("meta", "repair", "drum")}
        scores = {k: b[k] for k in b.files if k not in ("real", "other")}
        real, other, half = b["real"], b["other"], 0.5 * float(a["seconds"])
    ref = reference(path)[0]
    truth = targets(d["meta"], ref)[:, 1:]
    held = d["meta"][:, 1] - d["meta"][:, 0] >= 0.35
    table = {}
    for name, q in scores.items():
        values = {
            "top": top(truth, q, scores["original"]).tolist(),
            "sustained_top": top(truth[held], q[held], scores["original"][held]).tolist(),
        }
        post = np.column_stack([q, other])
        for threshold in settings["doubling"]:
            events = decode_events(d, real, post, settings["threshold"], threshold)
            pred = np.array(
                [(e.start, e.end, e.pitch, e.part) for e in events if e.part != PERC]
            ).reshape(-1, 4)
            values[f"section_{threshold:.2f}"] = counts(ref, pred).tolist()
            if threshold == 0.44:
                values["pitch"] = counts(ref, pred, section=False).tolist()
                values["later"] = counts(ref[ref[:, 0] >= half], pred[pred[:, 0] >= half]).tolist()
        table[name] = values
    return table


def aggregate(rows):
    result = {}
    for name, metrics in rows[0].items():
        totals = {}
        for metric in metrics:
            x = np.sum([r[name][metric] for r in rows], axis=0)
            if metric in ("top", "sustained_top"):
                n, h, a, b, c, changed, gains, losses = map(int, x)
                totals[metric] = {
                    "n": n,
                    "correct": h,
                    "single": a,
                    "single_correct": b,
                    "multiple": n - a,
                    "two_correct": c,
                    "changed": changed,
                    "wins": gains,
                    "losses": losses,
                    "accuracy": h / max(1, n),
                    "both": c / max(1, n - a),
                }
            else:
                totals[metric] = summarize(x)
        result[name] = totals
    return result


def paired(passages, metric="section_0.44"):
    """Paired bootstrap over whole passages. Repeated takes stay in the same draw."""
    rng = np.random.default_rng(4519)
    sample = rng.integers(len(passages), size=(20000, len(passages)))

    def totals(name):
        x = np.array(
            [
                [passage[name][metric][key] for key in ("correct", "predicted", "reference")]
                for passage in passages.values()
            ]
        )
        a, b, c = x[sample].sum(axis=1).T
        return 2 * a / np.maximum(1, b + c)

    ref = totals("fusion_shared")
    return {
        name: np.quantile(ref - totals(name), [0.025, 0.975]).tolist()
        for name in next(iter(passages.values()))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("seal")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    verify_run(Path.cwd(), args.run, args.seal)
    settings = json.loads((args.run / "freeze.json").read_text())["settings"]
    paths = material(settings["split"])
    rows = [grade_file(path, args.run / path.name, settings) for path in paths]
    total = aggregate(rows)
    passages = {paths[i].stem[:7]: aggregate(rows[i : i + 4]) for i in range(0, len(rows), 4)}
    report = {
        "seal": args.seal,
        "settings": settings,
        "total": total,
        "passages": passages,
        "fusion_minus_each_95": paired(passages) if settings["split"] == "test" else {},
        "references": file_manifest(Path.cwd(), [ANNOTATIONS / (p.stem + ".csv") for p in paths]),
        "takes": dict(zip([p.stem for p in paths], rows, strict=True)),
    }
    output = args.output or Path("outputs/resonance") / (args.run.name + ".json")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(
        "variant                         top-1    both   pitch   later    "
        + " ".join(f"{h:>6.2f}" for h in settings["doubling"])
    )
    for label, row in total.items():
        values = [
            row["top"]["accuracy"],
            row["top"]["both"],
            row["pitch"]["f1"],
            row["later"]["f1"],
        ]
        values.extend(row[f"section_{d:.2f}"]["f1"] for d in settings["doubling"])
        print(f"{label:29}", " ".join(f"{100 * x:6.2f}" for x in values))


if __name__ == "__main__":
    main()
