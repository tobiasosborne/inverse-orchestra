"""Decode one or four previously measured BSED takes using one fixed section selector."""

import argparse
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.bridge.sync import Match, synchronize
from experiments.corroboration import Model, apply, features
from experiments.corroboration.pairs import Partner
from experiments.corroboration.panel import inputs, partners, routes
from experiments.orchestral_evidence.listen import JOINT
from experiments.performances.warp import audio, spectrum
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections import trained
from experiments.sections.detect import events, infer
from experiments.sections.views import VIEWS, Views

from .duet_data import dump
from .sections_audio import bsed

FIT = Path("runs/corroboration/fit")
FIT_SEAL = "2d7e341b3ee44a1ee481a1b4452856eef95a1e140f67eaf7a2ca9e0390c42c43"
ARMS = (
    "single",
    "self",
    "one",
    "three",
    "self_three",
    "natural_self",
    "displaced",
    "rotated",
    "ungated",
    "copy",
    "wrong",
    "wrong_forced",
)
PRIMARY = "three"


def listeners():
    pins = verify_run(Path.cwd(), FIT, FIT_SEAL)
    result = {}
    for n in (1, 3):
        file = FIT / f"model-{n}.json"
        result[n] = Model.load(file, pins[str(file)])
    return result


def event_table(notes):
    return np.array(
        [(n.start, n.end, n.pitch, n.part, n.source, n.affinity) for n in notes], float
    ).reshape(-1, 6)


def fixed_alignment(local):
    edges = np.array([0.0, float(max(1, local.meta[:, 1].max()))])
    return Match(edges, edges, np.ones(2), 0, True)


def score(local, env, key, companions, models, impostor=None):
    """Corroboration can change local acceptance and assignment only."""
    first = companions[:1]
    result = {"single": event_table(events(local, env, additional=True))}

    def make(name, n, peers, method="paired", **opts):
        f = features(local, key, peers, **opts)
        scored = apply(local, f, models[n], method)
        result[name] = event_table(events(scored, env, "boost", additional=True))

    make("one", 1, first)
    make("self", 1, first, "self")
    if len(companions) == 3:
        make("three", 3, companions)
        make("self_three", 3, companions, "self")
    make("displaced", 1, first, displacement=5.0)
    make("rotated", 1, first, rotate=True)
    make("ungated", 1, first, gate=False)
    identity = fixed_alignment(local)
    make("copy", 1, [Partner(key, local, identity)])
    # Give the self-only fit full weight without consulting another recording.
    make("natural_self", 1, [Partner("unit-weight", local, identity)], "self")
    if impostor is not None:
        make("wrong", 1, [impostor])
        forced = replace(impostor, timing=replace(impostor.timing, accepted=True))
        make("wrong_forced", 1, [forced], gate=False)
    for name in ("copy", "wrong", "one", "three"):
        if name not in result:
            continue
        abstained = (
            name == "copy"
            or (name == "wrong" and not impostor.timing.accepted)
            or (name == "one" and not first[0].timing.accepted)
            or (name == "three" and not any(p.timing.accepted for p in companions))
        )
        if abstained and not np.array_equal(result[name], result["single"]):
            raise ValueError(f"{name} altered a decision at zero trust")
    return result


def wrong_paths(paths):
    """Pair all four versions with another work of similar median duration."""
    import soundfile as sf

    sets = [paths[i : i + 4] for i in range(0, len(paths), 4)]
    order = sorted(
        range(len(sets)), key=lambda i: np.median([sf.info(p).duration for p in sets[i]])
    )
    mapping = {}
    for a, b in zip(order[::2], order[1::2], strict=True):
        for left, right in zip(sets[a], sets[b], strict=True):
            match, _ = synchronize(spectrum(audio(left))[0], spectrum(audio(right))[0])
            k, j = file_sha256(left), file_sha256(right)
            mapping[k] = (j, match)
            mapping[j] = (k, match.reversed())
    return mapping


def assets():
    return [
        *inputs(),
        Path(__file__),
        "benchmarks/corroboration.md",
        "scripts/duet_data.py",
        "experiments/orchestral_evidence/listen.py",
        trained.MODEL,
        trained.RECORD,
        trained.PROFILE / "refit.npz",
        trained.RECEIPT,
        trained.WEIGHTS,
        FIT / "seal.json",
        FIT / "model-1.json",
        FIT / "model-3.json",
    ]


def run(out):
    wavs = bsed()[40:]
    keys = [file_sha256(p) for p in wavs]
    views = Views()
    panel = out / "panel.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[*assets(), *wavs, *(views.path(v, k) for k in keys for v in VIEWS)],
        outputs=[panel, *(out / (k + ".npz") for k in keys)],
        settings={
            "stage": "development",
            "primary": PRIMARY,
            "arms": ARMS,
            "primary_metric": "section100",
            "fit": FIT_SEAL,
            "versions": {
                k: version(k) for k in ("numpy", "scipy", "scikit-learn", "soxr", "soundfile")
            },
        },
    )
    matches = routes(keys)
    wrong = wrong_paths(wavs)
    models = listeners()
    weights, decode = trained.load(JOINT)
    observations = {}
    amplitude = {}
    for k in keys:
        d = [views.load(v, k) for v in VIEWS]
        observations[k] = infer(d, weights, decode)
        amplitude[k] = d[0]["env"]
    info = []
    for i, k in enumerate(keys):
        companions = list(partners(keys, i, observations, matches))
        j, warp = wrong[k]
        fake = Partner(j, observations[j], warp)
        result = score(observations[k], amplitude[k], k, companions, models, fake)
        if set(result) != set(ARMS):
            raise ValueError("Incomplete panel")
        with (out / (k + ".npz")).open("xb") as f:
            np.savez_compressed(f, **result)
        info.append(
            {
                "audio": k,
                "paired": [p.key for p in companions],
                "eligible": [p.timing.accepted for p in companions],
                "impostor": j,
                "impostor_eligible": warp.accepted,
                "proposals": len(observations[k].meta),
                "emitted": {a: len(r) for a, r in result.items()},
            }
        )
    dump(panel, info)
    seal = frozen.seal()
    verify_run(Path.cwd(), out, seal)
    print("Audio files", len(keys), "impostors accepted", sum(v["impostor_eligible"] for v in info))
    print("Forecast seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
