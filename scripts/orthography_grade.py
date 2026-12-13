"""Audit signed forecasts against withheld MusicXML spellings and signature runs."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.orthography.decode import DIATONIC
from experiments.orthography.spelling import STANDARD
from experiments.provenance import file_sha256
from experiments.provenance.history import verify_history

from .duet_data import dump
from .orthography_inputs import CONDITIONS, checked, material, signed, subset
from .orthography_predict import ARMS, SPELL


def changes(reference, estimated, tolerance):
    """Match changes into the same signed key, with each boundary consumed once."""
    truth = np.flatnonzero(np.diff(reference)) + 1
    predicted = np.flatnonzero(np.diff(estimated)) + 1
    count = 0
    for target in np.unique(reference[truth]):
        a = truth[reference[truth] == target]
        b = predicted[estimated[predicted] == target]
        i = j = 0
        while i < len(a) and j < len(b):
            if abs(a[i] - b[j]) <= tolerance:
                count += 1
                i += 1
                j += 1
            elif a[i] < b[j]:
                i += 1
            else:
                j += 1
    return count


def grade(meter, notes, ref, trial, condition):
    heard, trace, keys, modes, steps = (
        trial[f"{condition}_{key}"] for key in ("notes", "trace", "keys", "mode", "steps")
    )
    same = (trace >= 0) & np.all(heard == notes[trace], axis=1)
    if len(set(trace[same])) != same.sum():
        raise ValueError("Duplicated source attack")
    target = ref["step"][trace[same]]
    fifths = ref["fifths"]
    mode = ref["mode"]
    known = mode >= 0
    bar = np.searchsorted(np.cumsum(meter[:, 2]), heard[:, 0], side="right")
    pc = heard[same, 2] % 12
    active = bar[same]
    if not np.array_equal(
        STANDARD[keys[:, active] + 7, modes[:, active], pc], steps[: len(ARMS), same]
    ):
        raise ValueError("Inconsistent signature and engraving")
    chromatic = ~DIATONIC[fifths[active] + 7, pc]
    # Diagnostic bound for this speller, even if an oracle supplied the
    # printed signature and selected the more useful mode in each measure.
    choices = [
        np.bincount(
            active, weights=STANDARD[fifths[active] + 7, m, pc] == target, minlength=len(meter)
        )
        for m in (0, 1)
    ]
    report = {
        "notes": len(notes),
        "observations": len(heard),
        "intact": int(same.sum()),
        "chromatic": int(chromatic.sum()),
        "bars": len(meter),
        "known_mode": int(known.sum()),
        "changes": int(np.count_nonzero(np.diff(fifths))),
        "oracle": int(np.maximum(*choices).sum()),
    }
    for arm, k, m in zip(ARMS, keys, modes, strict=True):
        report[arm] = {
            "signature": int((k == fifths).sum()),
            "mode": int((known & (m == mode)).sum()),
            "both": int((known & (m == mode) & (k == fifths)).sum()),
            "changes": int(np.count_nonzero(np.diff(k))),
            "remarks": int(np.count_nonzero((np.diff(k) != 0) | (np.diff(m) != 0))),
            "exact": changes(fifths, k, 0),
            "near": changes(fifths, k, 2),
        }
    for arm, spelling in zip(SPELL, steps[:, same], strict=True):
        success = spelling == target
        report.setdefault(arm, {}).update(
            letters=int(success.sum()), altered=int(success[chromatic].sum())
        )
    return report


def item(job):
    row, source, answer, forecast = job
    meter, notes = material(source)
    with np.load(answer, allow_pickle=False) as data:
        ref = dict(data)
    with np.load(forecast, allow_pickle=False) as data:
        scores = {k: grade(meter, notes, ref, data, k) for k in CONDITIONS}
    return dict({k: row[k] for k in ("key", "role", "composer")}, scores=scores)


def balanced(rows, arm, key, total):
    groups = {}
    for composer, r in rows:
        if r[total]:
            groups.setdefault(composer, []).append(r[arm][key] / r[total])
    return {k: float(np.mean(v)) for k, v in sorted(groups.items())}


def paired(a, b):
    if set(a) != set(b):
        raise ValueError("Mismatched composers")
    delta = np.array([a[k] - b[k] for k in a])
    draws = np.random.default_rng(6251).choice(delta, (20000, len(delta))).mean(axis=1)
    return {
        "mean": delta.mean(),
        "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        "wins": int(sum(delta > 0)),
        "ties": int(sum(delta == 0)),
        "losses": int(sum(delta < 0)),
    }


def summarize(entries, condition):
    rows = [(r["composer"], r["scores"][condition]) for r in entries]
    population = Counter()
    for _, r in rows:
        population.update({k: v for k, v in r.items() if isinstance(v, int)})
    report = {
        "counts": dict(population),
        "files": len(rows),
        "composers": len({k for k, _ in rows}),
        "explicit_mode_files": sum(r["known_mode"] > 0 for _, r in rows),
    }
    for arm in SPELL:
        values = Counter()
        for _, r in rows:
            values.update(r[arm])
        scores = {"counts": dict(values)}
        fields = [("letters", "intact"), ("altered", "chromatic")]
        if arm in ARMS:
            fields.append(("signature", "bars"))
            scores["perfect_signatures"] = sum(r[arm]["signature"] == r["bars"] for _, r in rows)
            scores["stable_files"] = sum(r[arm]["changes"] == 0 for _, r in rows)
        for key, total in fields:
            scores[key + "_macro"] = np.mean(list(balanced(rows, arm, key, total).values()))
            scores[key + "_pooled"] = values[key] / max(1, population[total])
        report[arm] = scores
    report["paired"] = {}
    for a, b, key, total in (
        ("local", "original", "signature", "bars"),
        ("local", "one", "signature", "bars"),
        ("local", "original", "letters", "intact"),
        ("proposed", "local", "letters", "intact"),
        ("proposed", "shuffled", "letters", "intact"),
    ):
        report["paired"][f"{a}-{b}-{key}"] = paired(
            balanced(rows, a, key, total), balanced(rows, b, key, total)
        )
    return report


def run(root, forecast, seal, dest, workers):
    verify_history(Path.cwd(), forecast, seal)
    settings = json.loads((forecast / "freeze.json").read_text())["settings"]
    manifest = signed(root, settings["panel"])
    rows = subset(root, settings["panel"], ("test", "transfer"))
    jobs = []
    for row in rows:
        filename = row["key"] + ".npz"
        paths = [checked(manifest, root / folder / filename) for folder in ("inputs", "answers")]
        jobs.append((row, *paths, forecast / "forecasts" / filename))
    with ProcessPoolExecutor(workers) as pool:
        graded = list(pool.map(item, jobs, chunksize=3))
    report = {"entries": graded, "source": file_sha256(Path(__file__)), "prediction": seal}
    for role in ("test", "transfer"):
        report[role] = {}
        for name in CONDITIONS:
            r = summarize([v for v in graded if v["role"] == role], name)
            report[role][name] = r
            print(
                role,
                name,
                *(f"{r[k]['signature_macro'] * 100:.3f}" for k in ARMS),
                *(f"{r[k]['letters_macro'] * 100:.3f}" for k in SPELL),
                "changes",
                r["counts"]["changes"],
                r["original"]["counts"]["changes"],
                r["local"]["counts"]["changes"],
            )
    verify_history(Path.cwd(), forecast, seal)
    if dest.exists():
        if json.loads(dest.read_text()) != report:
            raise ValueError("Keep the first grades")
    else:
        dump(dest, report)
    print("Grades", file_sha256(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("forecast", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    run(args.root, args.forecast, args.seal, args.out, args.workers)
