"""Check whether two recordings support the same featured vocal line."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.aria.parts import panels
from experiments.aria.register import STEPS
from experiments.bridge.sync import synchronize
from experiments.bridge.voice import evidence, variants
from experiments.performances.warp import audio, spectrum
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.views import VIEWS, Views

from .duet_data import dump
from .solo_editions import TRIALS

TAKES = {
    "amsterdam": (
        Path("runs/aria/concert/performance.wav"),
        Path("runs/aria/second-register"),
        "f1f86b2c478b99af535ac504a0ee635cdd10cf80d7d37c61e1fde01d47375af4",
        Path("outputs/aria/concert/evidence"),
    ),
    "dupage": (
        Path("data/mahler/4.mp3"),
        Path("runs/aria/register"),
        "ab822abe25e64889a50f5f5cbd234511d0471d6779b46c8a0f8c6a3ec540752f",
        Path("runs/sections/acoustic"),
    ),
}


def inputs():
    files = []
    registry = {}
    for name, (wav, register, signature, cache) in TAKES.items():
        key = file_sha256(wav)
        installed = verify_run(Path.cwd(), register, signature)
        values = register / (key + ".npz")
        root, pin = TRIALS[name]
        outputs = verify_run(Path.cwd(), root, pin)
        original = (
            root / "reading/estimates.npz"
            if name == "amsterdam"
            else root / "estimates" / (key + ".npz")
        )
        if str(values) not in installed or str(original) not in outputs:
            raise ValueError("Expected paired registered and single estimates for each input")
        v = Views(directory=cache)
        registry[name] = (wav, values, original, v, key)
        files.extend(
            [
                wav,
                values,
                original,
                register / "seal.json",
                root / "seal.json",
                *(v.path(view, key) for view in VIEWS),
            ]
        )
    return files, registry


def measurements(wav, values, original, views, key):
    with np.load(values, allow_pickle=False) as data:
        raw = np.stack([data[str(i)].astype(np.float32) for i in STEPS])
    sensors = panels([views.load(v, key) for v in VIEWS], raw.shape[-1])
    obs = evidence(raw, sensors, sf.info(wav).duration)
    pitch, notes = obs.decode()
    with np.load(original, allow_pickle=False) as ref:
        if not np.array_equal(ref["solo_pitch"], pitch) or not np.allclose(
            ref["solo_notes"], notes, rtol=0, atol=1.0e-6
        ):
            raise ValueError("Single recording control did not reproduce the first estimates")
    return obs


def issue(dest):
    files, registry = inputs()
    job = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            *files,
            *Path("experiments/bridge").glob("*.py"),
            Path(__file__),
            "scripts/duet_data.py",
            "scripts/solo_editions.py",
            "experiments/performances/warp.py",
            "experiments/lied/decode.py",
            "experiments/aria/parts.py",
            "experiments/aria/register.py",
            "experiments/aria/solo.py",
            "experiments/sections/views.py",
            "experiments/provenance/cache.py",
        ],
        outputs=[dest / (k + ".npz") for k in TAKES] + [dest / "match.npz", dest / "summary.json"],
        settings={
            "stage": "development",
            "primary": "paired",
            "same_work": True,
            "clock": "target",
        },
    )
    a, b = registry.values()
    x, cx = spectrum(audio(a[0]))
    y, cy = spectrum(audio(b[0]))
    match, report = synchronize(x, y)
    report["spectral_tuning_cents"] = [cx, cy]
    with (dest / "match.npz").open("xb") as f:
        np.savez_compressed(f, **vars(match))
    first, second = measurements(*a), measurements(*b)
    for name, left, right, pair in (
        ("amsterdam", first, second, match),
        ("dupage", second, first, match.reversed()),
    ):
        records = {}
        report[name] = {}
        for method, s in variants(left, right, pair):
            pitch, notes = s.decode()
            records[method + "_pitch"] = pitch
            records[method + "_notes"] = notes
            report[name][method] = {
                "notes": len(notes),
                "sung_seconds": float((pitch > 0).sum() / 25),
            }
        with (dest / (name + ".npz")).open("xb") as f:
            np.savez_compressed(f, **records)
        print(name, report[name])
    dump(dest / "summary.json", report)
    seal = job.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Pair seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    issue(p.parse_args().out)
