"""Secondary multi-recording test. Vary attack selection under frozen Andante clocks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.bridge.sync import synchronize
from experiments.conductor import Clock
from experiments.corroboration import apply, features
from experiments.corroboration.pairs import Partner
from experiments.gatescore import load, rewrite
from experiments.orchestral_evidence.listen import JOINT, combine
from experiments.performances.warp import audio, spectrum
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections import trained
from experiments.sections.detect import events, infer, original
from experiments.sections.views import VIEWS, Views
from orchestra.parts import PERC
from symphony.desks import assign
from symphony.movement import describe, revalue
from symphony.quantize import locate, quantized_clock
from symphony.score import Score
from symphony.transcribe import edition

from .clock_reprint import sources, write
from .corroboration_predict import FIT_SEAL, assets, listeners
from .duet_data import dump

PAIR = Path("outputs/performances/pair-1")
SYNC = "c9efb66b8e65460149c14fcceba7edf023b76c5255007627ea8c8ab5984c3ae1"
BASES = {
    "left": (
        Path("data/mahler/2.mp3"),
        Path("runs/sections/acoustic"),
        "1b56b73d6895f916743d3460d0239d6bd4a32f4a19bab03e0a332d8c09aeb575",
    ),
    "right": (
        Path("runs/concert/andante/performance.wav"),
        Path("outputs/concert/andante/workspace/evidence"),
        "bfb33bb59eb1e6b870ac4c97cd80b55cb5de67a96a91a39d81ea2ddb4a733856",
    ),
}
LENGTHS = Path("runs/gatescore/fit/model.json")
LENGTHS_SHA = "979134416dc433bf9b645400eac82b34d1b03d0cd6cee2caa245771eae6cb9ee"
PANEL = {
    "single": ("single", "large-shorter"),
    "one": ("one", "large-shorter"),
    "self": ("self", "large-shorter"),
    "displaced": ("displaced", "large-shorter"),
    "ungated": ("ungated", "large-shorter"),
    "keep": ("keep", "large-shorter"),
    "single-values": ("single", "large-shorter"),
    "one-values": ("one", "large-shorter"),
    "native": ("single", "native"),
    "native-pair": ("one", "native"),
    "shorter": ("single", "native-shorter"),
    "shorter-pair": ("one", "native-shorter"),
}


def checked():
    members = verify_run(Path.cwd(), PAIR / "sync", SYNC)
    path = PAIR / "sync/clocks.json"
    if str(path) not in members:
        raise ValueError("Missing sealed clocks")
    clocks = json.loads(path.read_bytes())
    files = [
        path,
        PAIR / "sync/seal.json",
        LENGTHS,
        Path(__file__),
        "benchmarks/corroboration-andante.md",
        *assets(),
        *sources(),
        *(Path("experiments/gatescore").glob("*.py")),
    ]
    sources_by_take = []
    for label, (wav, cache, seal) in BASES.items():
        folder = PAIR / label
        files_by_take = verify_run(Path.cwd(), folder, seal)
        info = json.loads((folder / "freeze.json").read_bytes())["settings"]
        key = file_sha256(wav)
        if key != info["audio"] or info["synchronization"] != SYNC:
            raise ValueError("Inconsistent source recording")
        old = {m: folder / "predictions" / m / "ledger.json" for _, m in PANEL.values()}
        if not {str(p) for p in old.values()} <= files_by_take.keys():
            raise ValueError("The score controls were not sealed")
        views = Views(directory=cache)
        files.extend(
            [
                wav,
                folder / "seal.json",
                folder / "freeze.json",
                *old.values(),
                *(views.path(v, key) for v in VIEWS),
            ]
        )
        sources_by_take.append((key, wav, views, old))
    return files, clocks, sources_by_take


def prepare(take, weights, estimator):
    key, _, views, _ = take
    blocks = [views.load(v, key) for v in VIEWS]
    drums = tuple(e for e in original(blocks[0], weights) if e.part == PERC)
    return infer(blocks, weights, estimator), blocks[0]["env"], drums


def assign_native(attacks, clock):
    edges, _ = quantized_clock(clock)
    starts, _ = locate(attacks, clock, edges)
    return tuple(assign(attacks, starts))


def preserve(baseline, attacks):
    """Retain the old desk for each surviving identified proposal."""
    known = {(a.source, a.part): a.chair for a in baseline if a.source >= 0}
    return tuple(replace(a, chair=known.get((a.source, a.part), a.chair)) for a in attacks)


def readings(key, local, peer, model, clock, example):
    evidence, env, drums = local

    def select(data, method):
        return assign_native(combine(events(data, env, method, additional=True), drums), clock)

    single = select(evidence, "joint")
    if single != example.attacks:
        raise ValueError("Failed to reproduce the original acoustic ledger")
    result = {"single": single}
    actual = features(evidence, key, [peer])
    for name, method, data in (
        ("one", "paired", actual),
        ("self", "self", actual),
        ("ungated", "paired", features(evidence, key, [peer], gate=False)),
        ("displaced", "paired", features(evidence, key, [peer], displacement=5)),
    ):
        result[name] = select(apply(evidence, data, model, method), "boost")
    result["keep"] = preserve(single, result["one"])
    return result


def perform(job):
    dest, name, attacks, clock, key, control = job
    dest.mkdir()
    try:
        score, detail = write(attacks, clock)
        if control is not None and Score.load(control) != score:
            raise RuntimeError("The single control must reproduce the archived ledger")
        if name.endswith("-values"):
            length_model = load(LENGTHS, LENGTHS_SHA)
            score = rewrite(score, {"contact": length_model["prior"]})
            score.validate_evidence(detail["tolerance_seconds"])
        dump(
            dest / "analysis.json",
            {"clock": clock.as_dict(), "published": describe(clock), "placement": detail},
        )
        row = edition(score, dest)
    except (ValueError, ArithmeticError) as exc:
        row = {"failure": str(exc)}
    dump(dest / "attempt.json", row | {"method": name, "audio": key})
    return dest.parent.parent.name, name, row.get("written", row.get("failure"))


def run(folder, workers):
    files, clocks, takes = checked()
    stamps = []
    for name, (key, *_) in zip(BASES, takes, strict=True):
        dest = folder / name
        stamp = begin_run(
            Path.cwd(),
            dest,
            inputs=files,
            outputs=[
                dest / "match.json",
                *(dest / "predictions" / m / "attempt.json" for m in PANEL),
            ],
            output_dirs=[dest / "predictions"],
            settings={
                "study": "exposed, fixed time maps",
                "primary": "one",
                "audio": key,
                "readings": PANEL,
                "fit_seal": FIT_SEAL,
                "synchronization": SYNC,
                "clock": "large-shorter",
            },
        )
        (dest / "predictions").mkdir()
        stamps.append((dest, stamp))
    match, report = synchronize(*(spectrum(audio(t[1]))[0] for t in takes))
    print(report, flush=True)
    model = listeners()[1]
    params = trained.load(JOINT)
    observed = [prepare(t, *params) for t in takes]
    jobs = []
    for i, ((dest, _), (key, _, _, old)) in enumerate(zip(stamps, takes, strict=True)):
        peer = Partner(takes[1 - i][0], observed[1 - i][0], match if i == 0 else match.reversed())
        native = Clock.from_dict(clocks["native"][i])
        options = readings(key, observed[i], peer, model, native, Score.load(old["native"]))
        dump(
            dest / "match.json",
            {
                "pair": report,
                "audio": key,
                "peer": peer.key,
                "attacks": {name: len(a) for name, a in options.items()},
            },
        )
        for name, (hearing, basis) in PANEL.items():
            raw = Clock.from_dict(clocks[basis.removesuffix("-shorter")][i])
            grid = revalue(raw, "shorter" if basis.endswith("-shorter") else "original")
            expected = old[basis] if hearing == "single" else None
            jobs.append((dest / "predictions" / name, name, options[hearing], grid, key, expected))
    with ProcessPoolExecutor(workers) as pool:
        for record in pool.map(perform, jobs):
            print(*record, flush=True)
    for dest, stamp in stamps:
        seal = stamp.seal()
        verify_run(Path.cwd(), dest, seal)
        print(dest, seal, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = p.parse_args()
    run(args.out, args.workers)
