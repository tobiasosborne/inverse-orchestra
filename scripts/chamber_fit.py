"""Fit two small linear listeners on the development mixtures only."""

import argparse
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

from experiments.beating import NAMES
from experiments.chamber.continuity import Linear, links, pairs, presence
from experiments.chamber.doubling import double_features
from experiments.chamber.inventory import VOCABULARY
from experiments.chamber.listening import Listening
from experiments.chamber.model import load, pack
from experiments.chamber.read import Reader
from experiments.chamber.trajectory import chairs
from experiments.library.play import Library
from experiments.provenance import begin_run, file_sha256, verify_run

from .chamber_data import DEVELOPMENT, panels, reference_files, roster, waveform
from .chamber_reference import load_reference
from .duet_metrics import pair


def examples(d, reference):
    notes = d["notes"]
    target = np.array([[a.start, a.end, a.pitch, a.chair.section] for a in reference.attacks])
    a, b = pair(target, notes, player=False).T
    real = np.zeros(len(notes), bool)
    real[b] = True
    chair = np.full(len(notes), -1)
    chair[b] = [reference.chairs.index(reference.attacks[r].chair) for r in a]
    # At a unison one observed pitch can refer to either player. Omit these
    # ambiguous links in training, keep every attack in evaluation.
    for p in set(notes[:, 2]):
        rows = np.flatnonzero(notes[:, 2] == p)
        attacks = target[target[:, 2] == p, 0]
        near = (abs(attacks - notes[rows, 0, None]) < 0.075).sum(axis=1)
        chair[rows[near > 1]] = -1
    prev = np.full(len(notes), -1)
    for k in range(len(reference.chairs)):
        ix = np.flatnonzero(chair == k)
        prev[ix[1:]] = ix[:-1]
    i, lag = pairs(len(notes))
    j = i - lag - 1
    keep = (chair[i] >= 0) & (chair[j] >= 0)
    return {"link": (links(d)[keep], prev[i[keep]] == j[keep]), "note": (presence(d), real)}


def fit(samples):
    """Average training weight by composition and take. Return portable coefficients."""
    count = Counter(k for k, _ in samples)
    models = {}
    for task in ("link", "note"):
        x, y, w = [], [], []
        for key, row in samples:
            a, b = row[task]
            x.append(a)
            y.append(b)
            w.append(np.full(len(b), 1 / (count[key] * len(b))))
        data, truth, weight = map(np.concatenate, (x, y, w))
        weight /= weight.mean()
        center = np.average(data, axis=0, weights=weight)
        scale = np.sqrt(np.average((data - center) ** 2, axis=0, weights=weight)).clip(0.02)
        model = LogisticRegression(alpha=1 / 0.018, max_iter=400, tol=1.0e-7)
        model.fit((data - center) / scale, truth, sample_weight=weight)
        beta = model.coef_[0] / scale
        models[task] = Linear(
            tuple(float(b) for b in beta), float(model.intercept_[0] - center @ beta)
        )
    return models


def development():
    bank = Listening()
    for row in panels()["dev"]:
        ref = load_reference(row, DEVELOPMENT)
        d = bank.read(waveform(row), row["files"][0]["sha256"])
        yield row, ref, d, examples(d, ref)


def second_targets(notes, attacks, seats):
    """One simultaneous partner still missing after individual pitch matching."""
    x = np.array([(e.start, e.end, e.pitch) for e in attacks])
    matched, observed = pair(x, notes, player=False, tol=0.075).T
    unused = np.setdiff1d(np.arange(len(attacks)), matched)
    target = np.zeros((len(notes), len(seats)), bool)
    cost = abs(notes[observed, 0, None] - x[unused, 0])
    valid = (notes[observed, 2, None] == x[unused, 2]) & (cost <= 0.07500001)
    for i, j in zip(*np.nonzero(valid), strict=True):
        a, b = attacks[matched[i]], attacks[unused[j]]
        valid[i, j] = (
            a.chair != b.chair
            and abs(a.start - b.start) <= 0.07500001
            and max(a.start, b.start) < min(a.end, b.end)
        )
    row, col = linear_sum_assignment(np.where(valid, cost, 1.0e6))
    for i, j in zip(row, col, strict=True):
        if valid[i, j]:
            for event in (attacks[matched[i]], attacks[unused[j]]):
                target[observed[i], seats.index(event.chair)] = True
    return target


def second_examples(d, ref, seats, reader):
    singles = dict(reader.proposals(d, seats, controls=False))["adapted"]
    path = np.full(len(d["notes"]), -1)
    for event in singles:
        path[event.source] = seats.index(event.chair)
    i, j, f = double_features(d, seats, path, path >= 0)
    return f, second_targets(d["notes"], ref.attacks, seats)[i, j]


def partner(samples):
    x = np.vstack([row[0] for row in samples])
    y = np.concatenate([row[1] for row in samples])
    center = x.mean(0)
    scale = x.std(0).clip(0.02)
    model = LogisticRegression(alpha=20.0, max_iter=400).fit((x - center) / scale, y)
    weights = model.coef_[0] / scale
    return Linear(tuple(float(v) for v in weights), float(model.intercept_[0] - center @ weights))


def pooled(d, seats, reader):
    tone, start = reader.anchor(d, seats)
    profile = tone.summaries(start)
    table = np.zeros((128, len(VOCABULARY), profile.shape[2]))
    for i, chair in enumerate(seats):
        table[:, VOCABULARY.index(chair.section)] += profile[:, i]
    return table


def read_beats(d, key, folder):
    with np.load(folder / (key + ".npz"), allow_pickle=False) as data:
        if not np.array_equal(data["notes"], d["notes"]) or tuple(data["names"]) != tuple(NAMES):
            raise ValueError("Mismatched acoustic measurements")
        d["beating"] = data["x"]


def train(dataset, bank):
    # The partner model must see paths made without the answers to this work.
    first = []
    others = []
    for row, ref, d, _ in dataset:
        outside = [(r["work"], z) for r, _, _, z in dataset if r["work"] != row["work"]]
        reader = Reader(fit(outside), bank)
        seats = chairs(roster(row))
        first.append(second_examples(d, ref, seats, reader))
        others.append(pooled(d, seats, reader))
    models = fit([(r["work"], z) for r, _, _, z in dataset])
    models["second"] = partner(first)
    return models, np.sum(others, axis=0)


def fit_sources(listener, beat_files, portfolio):
    paths = [
        Path(__file__),
        "scripts/chamber_reference.py",
        "scripts/chamber_data.py",
        "scripts/duet_metrics.py",
        "benchmarks/urmp.json",
        "runs/chamber/dev.json",
        "runs/library/bank.npz",
        portfolio / "seal.json",
        portfolio / "linear.npz",
        *beat_files,
    ]
    for folder in ("chamber", "beating", "library", "portfolio"):
        paths.extend(sorted(Path("experiments", folder).glob("*.py")))
    for r in panels()["dev"]:
        audio = waveform(r)
        paths.extend([audio, *reference_files(r, DEVELOPMENT)])
        paths.append(listener.bank.path(listener.bank.key(audio)))
    return paths


def run(folder, beats, beat_seal, portfolio, portfolio_seal):
    beat_files = verify_run(Path.cwd(), beats, beat_seal)
    verify_run(Path.cwd(), portfolio, portfolio_seal)
    listener = Listening()
    for r in panels()["dev"]:
        listener.read(waveform(r), r["files"][0]["sha256"])
    output = folder / "reader.npz"
    receipt = begin_run(
        Path.cwd(),
        folder,
        inputs=fit_sources(listener, beat_files, portfolio),
        outputs=[output],
        settings={
            "beating": beat_seal,
            "portfolio": portfolio_seal,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "training_audio": sorted(r["files"][0]["sha256"] for r in panels()["dev"]),
        },
    )
    dataset = list(development())
    for r, _, d, _ in dataset:
        read_beats(d, r["files"][0]["sha256"], beats)
    bank = Library()
    models, donor = train(dataset, bank)
    with np.load(portfolio / "linear.npz", allow_pickle=False) as classifier:
        parameters = pack(models, donor, classifier["mixed"], bank.digest)
    with output.open("xb") as f:
        np.savez_compressed(f, **parameters)
    digest = file_sha256(output)
    load(output, digest)
    seal = receipt.seal()
    verify_run(Path.cwd(), folder, seal)
    print("Chamber weights", digest)
    print("Training seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("beat_seal")
    p.add_argument("portfolio_seal")
    p.add_argument("--out", type=Path, default=Path("runs/chamber/fit"))
    p.add_argument("--beats", type=Path, default=Path("runs/beating/r3"))
    p.add_argument("--portfolio", type=Path, default=Path("runs/portfolio/heads"))
    args = p.parse_args()
    run(args.out, args.beats, args.beat_seal, args.portfolio, args.portfolio_seal)
