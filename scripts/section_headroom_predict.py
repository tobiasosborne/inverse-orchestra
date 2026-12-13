"""Reproduce the 32 exposed BSED readings and freeze their candidate layers."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.corroboration import Model, apply, features
from experiments.corroboration.panel import GATE, GATE_SEAL, partners, routes
from experiments.orchestral_evidence.listen import JOINT
from experiments.performances.warp import RATE, audio
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.provenance.history import verify_history
from experiments.section_headroom.propose import BUDGETS, PRIMARY, harmonics, project, select
from experiments.sections import trained
from experiments.sections.context import scores
from experiments.sections.detect import events, infer
from experiments.sections.pool import clusters, gather
from experiments.sections.views import VIEWS, Views

from .corroboration_predict import FIT, FIT_SEAL, event_table
from .sections_audio import bsed

FIRST = Path("outputs/corroboration/first")
CARD = Path("benchmarks/corroboration-first.json")
SEAL = "3848056e98d4f6fdffc91b3851f13296174445110c75c89c8868ec1c53bfb769"
MODEL = "a2aee464f0dcad4bf13f9683ebaa57de1abb59db4d5098e6fadf83da422cac40"
WEIGHTS = FIT / "model-3.json"
DEST = Path("runs/section-headroom/first")


def inventory(blocks, weights, meta):
    """Retain pre-pooling times and the selected member of each of the five views."""
    active = [(k, d) for k, d in enumerate(blocks) if len(d["meta"])]
    if not 0 < float(blocks[0]["seconds"]) < 60:
        raise ValueError("This reconstruction assumes one region")
    real = np.concatenate([scores(d, weights)[0] for _, d in active])
    raw = np.vstack(
        [
            np.column_stack(
                [d["meta"][:, 0], d["meta"][:, 2], np.full(len(d["meta"]), i), d["repair"]]
            )
            for i, d in active
        ]
    )
    t, pitch, view, repair = raw.T
    strength = np.where(view == 0, 1.3, 1.0) * (0.03 + 0.68 * real + 0.29 * repair)
    ids = clusters(t, pitch, strength, view.astype(int), len(blocks))
    w = gather(strength, ids)
    w /= w.sum(1, keepdims=True)
    time = np.einsum("ij,ij->i", w, gather(t, ids))
    order = np.argsort(time, kind="stable")
    ids = ids[order]
    if not np.allclose(time[order], meta[:, 0], atol=1e-7, rtol=0):
        raise ValueError("Cannot reproduce pool timing")
    a, b = np.nonzero(ids >= 0)
    if not np.array_equal(pitch[ids[a, b]], meta[a, 2]) or len(np.unique(ids[a, b])) != len(a):
        raise ValueError("Unexpected pooling membership")
    return raw, ids


def generate(job):
    wavs, keys, matches, out = job
    with threadpool_limits(1):
        cache = Views()
        weights, decoder = trained.load(JOINT)
        model = Model.load(WEIGHTS, MODEL)
        tables = {}
        old = {}
        raw = {}
        for k in keys:
            blocks = [cache.load(v, k) for v in VIEWS]
            tables[k] = infer(blocks, weights, decoder)
            raw[k] = (*inventory(blocks, weights, tables[k].meta), blocks[0]["env"])
            with np.load(FIRST / (k + ".npz"), allow_pickle=False) as data:
                old[k] = {n: data[n] for n in ("single", "three")}
        for i, k in enumerate(keys):
            local = tables[k]
            group = list(partners(keys, i, tables, matches))
            paired = apply(local, features(local, k, group), model)
            entries, membership, env = raw[k]
            for arm, source, method in (("single", local, "joint"), ("three", paired, "boost")):
                new = event_table(events(source, env, method, additional=True))
                if not np.array_equal(new, old[k][arm]):
                    raise ValueError(f"{arm} does not reproduce the archived prediction")
            x = audio(wavs[i])
            h = harmonics(x)
            allies = [(old[v.key]["single"], v.timing) for v in group]
            extra, sham = [
                project(local.meta, allies, h, len(x) / RATE, displace=s) for s in (False, True)
            ]
            additions = {
                f"{mode}_{round(rate * 100)}": selected
                for rate in BUDGETS
                for mode, selected in select(extra, sham, len(old[k]["three"]), rate).items()
            }
            with (out / (k + ".npz")).open("xb") as f:
                np.savez_compressed(
                    f,
                    meta=local.meta[:, :3],
                    raw=entries,
                    membership=membership,
                    single_scores=local.scores("joint"),
                    three_scores=paired.boosted,
                    support=local.support,
                    proposals=extra,
                    sham=sham,
                    **old[k],
                    **additions,
                )
            print(k[:10], len(local.meta), len(extra), len(sham), flush=True)


def run(dest, workers):
    record = json.loads(CARD.read_text())
    if record["forecast"] != SEAL or file_sha256(FIT / "seal.json") != FIT_SEAL:
        raise ValueError("Unverified controls")
    signed = verify_history(Path.cwd(), FIRST, SEAL, revision=record["revision"])
    spec = json.loads((FIRST / "freeze.json").read_text())
    panel = json.loads((FIRST / "panel.json").read_text())[8:]
    keys = [v["audio"] for v in panel]
    wave = bsed()[48:]
    if len(set(keys)) != 32 or keys != [file_sha256(p) for p in wave]:
        raise ValueError("Unexpected BSED panel")
    matches = routes(keys)
    cache = Views()
    files = [*wave, *(cache.path(v, k) for k in keys for v in VIEWS)]
    for p in files:
        if file_sha256(p) != spec["inputs"][str(p.resolve().relative_to(Path.cwd()))]:
            raise ValueError("Changed protected evidence")
    if any(v["proposals"] <= 0 for v in panel) or len(matches) != 96:
        raise ValueError("Incomplete panel")
    inputs = [
        *files,
        CARD,
        FIRST / "seal.json",
        FIRST / "freeze.json",
        *map(Path, signed),
        *[
            Path(p)
            for p in spec["inputs"]
            if p.endswith(".py")
            or p.startswith(("weights/", "runs/provenance/", "runs/sections/fit/"))
        ],
        Path("scripts/section_headroom_predict.py"),
        Path("scripts/models.sha256"),
        Path("orchestra/listen.py"),
        Path("experiments/section_headroom/__init__.py"),
        Path("experiments/section_headroom/propose.py"),
        *(
            Path(line.split(maxsplit=1)[1])
            for line in Path("scripts/models.sha256").read_text().splitlines()
            if line
        ),
        WEIGHTS,
        FIT / "seal.json",
        GATE / "gate.json",
        GATE / "paths.npz",
        GATE / "seal.json",
    ]
    out = dest / "tables"
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[out / (k + ".npz") for k in keys],
        output_dirs=[out],
        settings={
            "stage": "exposed BSED 13–20",
            "original": SEAL,
            "gate": GATE_SEAL,
            "model": MODEL,
            "keys": keys,
            "budgets": BUDGETS,
            "primary": "combined",
            "rate": PRIMARY,
        },
    )
    out.mkdir()
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(
                generate,
                [(wave[j : j + 4], keys[j : j + 4], matches, out) for j in range(0, 32, 4)],
            )
        )
    h = trial.seal()
    verify_run(Path.cwd(), dest, h)
    print("Predictions", h, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    args = p.parse_args()
    run(args.out, args.workers)
