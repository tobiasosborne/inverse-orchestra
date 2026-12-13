"""Write and seal clock alternatives and controls on identical anonymous attacks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import denomination
from experiments.metre_rank import Model, adjust, select
from experiments.metre_rank.hypotheses import generate
from experiments.provenance import begin_run, file_sha256, manifest_digest
from scripts.metre_rank_data import OUT, ROOT, catalog, dump, inputs, listen
from symphony.chamber import write_attacks
from symphony.score import Score
from symphony.transcribe import edition

ABLATIONS = {
    "no_durations": ("duration", "holds"),
    "no_phrases": ("entry", "closure", "accent", "motif", "holds"),
    "no_conventions": ("secondary", "tempo", "simple", "cut", "compound", "short"),
    "no_seed": ("seed",),
    "no_rests": (),
}


def models(fit, seal):
    """Check all submitted model bytes without opening any training material."""
    path = fit / "seal.json"
    if file_sha256(path) != seal:
        raise ValueError("Wrong model seal")
    record = json.loads(path.read_bytes())
    for name, digest in record["outputs"].items():
        if Path(name).parent != fit or file_sha256(name) != digest:
            raise ValueError("Changed model bundle")
    assignments = json.loads((fit / "assignments.json").read_bytes())
    index = {k: fit / model for k, model in assignments.items()}
    if not all(
        str(model) in record["outputs"] and model.name.startswith("omit-")
        for model in index.values()
    ):
        raise ValueError("Expected signed work-omission models")
    return index


def controls(pool, model, top, attacks):
    yield "rule", select(pool, limit=1)[0].clock
    raw = pool.proposals[model.values(pool).argmax()].clock()
    yield "no_pauses", adjust(raw, pool, pauses=False)[0]
    yield "no_timing", adjust(raw, pool, timing=False)[0]
    for name, omit in ABLATIONS.items():
        keep = np.array([key not in omit for key in pool.features])
        scores = pool.x @ (model.weights * keep)
        if name == "no_seed":
            scores[[a.pulse.tag == "seed" for a in pool.proposals]] = -np.inf
        elif name == "no_rests":
            scores[[a.first > 0 for a in pool.proposals]] = -np.inf
        clock = pool.proposals[scores.argmax()].clock()
        yield name, adjust(clock, pool, pauses=(name != "no_phrases"))[0]
    # Stress test the strongest printed unit from an independent song prior.
    # This deliberately overrides abstention to expose convention mismatches.
    vote = denomination.infer(top, attacks)
    yield (
        "song_unit",
        denomination.rescale(top, max(vote.probabilities, key=vote.probabilities.get)),
    )


def predict_one(job):
    key, source, model_file, out = job
    d, attacks, seed = listen(key, source)
    model = Model.load(model_file)
    pool = generate(d, attacks, seed)
    ranked = select(pool, model=model, limit=5)
    clocks = {"chamber": seed}
    clocks.update({f"rank{i + 1}": r.clock for i, r in enumerate(ranked)})
    clocks.update(controls(pool, model, ranked[0].clock, attacks))
    root = out / key
    root.mkdir()
    records, cache = {}, {}
    for name, clock in clocks.items():
        canonical = clock.as_dict()
        del canonical["source"], canonical["score"]
        digest = manifest_digest(canonical)
        if digest not in cache:
            try:
                score, _ = write_attacks(attacks, clock)
                if score.attacks != attacks:
                    raise RuntimeError("Acoustic assignments changed")
                if name == "chamber" and score != Score.load(source[0]):
                    raise RuntimeError("Did not reproduce original chamber ledger")
                folder = root / name
                report = edition(score, folder)
                cache[digest] = {
                    "folder": name,
                    "written": report["written"],
                    "bars": len(score.bars),
                }
            except (ArithmeticError, ValueError) as exc:
                cache[digest] = {"failure": str(exc)}
        records[name] = cache[digest] | {"clock": clock.as_dict()}
    dump(
        root / "report.json",
        {
            "attempts": records,
            "model": file_sha256(model_file),
            "attacks": len(attacks),
            "ranked": [r.as_dict() for r in ranked],
            "candidates": len(pool.proposals),
        },
    )
    return len(cache), sum("failure" in v for v in cache.values())


def predict(out, fit, seal, workers):
    index = models(fit, seal)
    sources = catalog()
    if set(index) != set(sources):
        raise ValueError("Incomplete panel")
    source_files = [
        *inputs(sources),
        Path(__file__),
        *sorted(set(index.values())),
        fit / "assignments.json",
        fit / "seal.json",
        denomination.DEFAULT,
        *sorted(Path("experiments/denomination").glob("*.py")),
        *sorted(Path("symphony/engraving").glob("*.py")),
        "symphony/placement.py",
        "symphony/chamber.py",
        "symphony/transcribe.py",
        "symphony/quantize.py",
        "orchestra/parts.py",
        "orchestra/notation.py",
        "experiments/chamber/length.py",
        *sorted(Path("experiments/values").glob("*.py")),
    ]
    run = begin_run(
        Path.cwd(),
        out,
        inputs=source_files,
        output_dirs=[out / "predictions"],
        outputs=[out / "predictions" / h / "report.json" for h in index],
        settings={"fit_seal": seal, "development": True, "limit": 5, "ablation": ABLATIONS},
    )
    (out / "predictions").mkdir()
    with ProcessPoolExecutor(workers) as executor:
        jobs = [(h, sources[h], p, out / "predictions") for h, p in index.items()]
        result = list(executor.map(predict_one, jobs))
    print("Distinct exports and failures", np.sum(result, axis=0), "seal", run.seal())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit_seal")
    p.add_argument("--fit", type=Path, default=ROOT / "fit")
    p.add_argument("--out", type=Path, default=OUT / "final")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    a = p.parse_args()
    predict(a.out, a.fit, a.fit_seal, a.workers)
