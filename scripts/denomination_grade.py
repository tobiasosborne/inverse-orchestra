"""Grade sealed predictions by work. Keep all test labels here and in simulation."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.denomination import COUNTS, UNITS
from experiments.provenance import verify_run
from scripts.denomination_fetch import ROOT, selection, surname
from scripts.denomination_predict import PANELS, PREDICTIONS, RUN


def measure(rows, composers):
    records = defaultdict(list)
    for work, d, p in rows:
        prob, prior = p["probabilities"], p["prior"]
        baseline = -np.log(prior[str(d)])
        donors = [
            -np.log(other["probabilities"][str(d)])
            for w, _, other in rows
            if w != work and p["numerator"] == other["numerator"]
        ]
        shuffled = np.mean(donors) if donors else baseline
        records[work].append(
            [
                -np.log(prob[str(d)]),
                baseline,
                shuffled,
                int(max(prob, key=prob.get)) == d,
                int(max(prior, key=prior.get)) == d,
                d in p["candidates"],
                len(p["candidates"]),
                p["choice"] is not None,
                p["choice"] == d,
            ]
        )
    scores = np.stack([np.mean(points, axis=0) for points in records.values()])
    loss, base, shuffled, top, common, cover, width, rate, hits = scores.mean(0)
    # Paired cluster bootstrap. The unit of the mean remains one work.
    _, ids = np.unique([composers[i] for i in records], return_inverse=True)
    k = ids.max() + 1
    weights = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), size=5000)[:, ids]
    gains = scores[:, 1:3] - scores[:, :1]
    bounds = np.quantile(weights @ gains / weights.sum(1, keepdims=True), [0.025, 0.975], axis=0)
    print(
        f"{len(rows)} spans, {len(records)} works by {k} composer groups. "
        f"Loss {loss:.5f} vs prior {base:.5f}, shuffle {shuffled:.5f}. "
        f"Gain {base - loss:.5f} {bounds[:, 0]}, {shuffled - loss:.5f} {bounds[:, 1]}. "
        f"Top {top:.4f} vs {common:.4f}. "
        f"Set coverage {cover:.4f}, width {width:.3f}. "
        f"Singletons {rate:.4f}, precision {hits / rate if rate else float('nan'):.4f}"
    )


def grade(split, mode, answers, composers):
    labels = json.loads((ROOT / f"{split}.json").read_bytes())
    rows, skipped = [], Counter()
    for key, d in labels.items():
        p = answers[f"{split}/{key}-{mode}.npz"]
        if p["numerator"] not in COUNTS or d not in UNITS:
            skipped[p["numerator"], d] += 1
            continue
        rows.append((int(key.split("-")[0]), d, p))
    print(split, mode, "unsupported", skipped)
    measure(rows, composers)
    if mode == "jitter":
        for n in COUNTS:
            subset = [row for row in rows if row[2]["numerator"] == n]
            if not subset:
                continue
            print("  ", n, "counts. (Printed, top, choice) by span")
            print(
                Counter(
                    (d, int(max(p["probabilities"], key=p["probabilities"].get)), p["choice"])
                    for _, d, p in subset
                )
            )
            measure(subset, composers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seal")
    verify_run(Path.cwd(), RUN, parser.parse_args().seal)
    answers = json.loads(PREDICTIONS.read_bytes())
    composers = [surname(row[2]) for row in selection()]
    for split in PANELS:
        for mode in ("clean", "jitter"):
            grade(split, mode, answers, composers)


if __name__ == "__main__":
    main()
