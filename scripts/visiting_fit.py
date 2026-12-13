"""Reduce the two openings to compact performance and studio settings."""

import argparse
import gc
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.visiting.catalogue import (
    PAIRS,
    PROFILES,
    TRAIN,
    checked,
    materials,
    models,
    read,
    sources,
)
from experiments.visiting.fit import estimate, gestures
from experiments.visiting.model import Ensemble, Gesture, Profile
from experiments.visiting.play import players
from symphony.score import Score


def fit_take(job):
    dest, take = job
    audio, ledger = materials("aria", take)
    score = Score.load(ledger)
    end = TRAIN[take]
    reference = read(audio, 0, end)
    control, log = gestures(reference, score)
    for kind in ("full", "studio"):
        full = kind == "full"
        variation = control if full else Gesture()
        dry = players(score, Profile(Ensemble(gesture=variation)), 0, end)
        fitted, diagnostic = estimate(dry, reference, variation, ensemble=full)
        del dry
        gc.collect()
        name = dest / f"{take}-{kind}.json"
        fitted.save(name)
        if Profile.load(name) != fitted:
            raise ValueError("Profile readback failed")
        log[kind] = {"digest": file_sha256(name), **diagnostic}
        print(name, file_sha256(name), flush=True)
    return take, log


def fit(dest):
    inputs = [checked(path) for name in PAIRS for path in materials("aria", name)]
    out = [dest / f"{name}-{kind}.json" for name in PAIRS for kind in ("full", "studio")]
    log = dest / "fit.json"
    frozen = begin_run(
        Path.cwd(),
        dest,
        inputs=[*inputs, *models(), *sources(), Path(__file__)],
        outputs=[*out, log],
        settings={"end_s": TRAIN},
    )
    with ProcessPoolExecutor(2) as pool:
        report = dict(pool.map(fit_take, [(dest, name) for name in PAIRS]))
    with log.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
    signature = frozen.seal()
    verify_run(Path.cwd(), dest, signature)
    print("Fit seal", signature)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROFILES)
    fit(parser.parse_args().out)
