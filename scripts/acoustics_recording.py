"""Fix development scores, excerpts and dry calibration stems for studio fitting."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.acoustics import DryTake, dry
from experiments.conductor import infer
from experiments.provenance import file_sha256
from experiments.sections.detect import original
from symphony.performance import PlayerSpec, score_digest
from symphony.quantize import arrange
from symphony.score import Score

from .acoustics_common import ROOT, config, dump, finish, freeze, stats

REAL = ROOT / "recording"
CONCERT = Path("data/mahler/2.mp3")
AUDIO_SHA = "16f9e387236d87991eef900f444cb7ae5e8d109ef4cc0a5d75c2caefd2558035"
INITIAL = Path("outputs/symphony/mahler-first/predictions") / AUDIO_SHA / "joint/ledger.json"
LEDGER_SHA = "67358988eb276646c22753e8805ac6177a2a00b61828bee99684583c4e4dbcf1"
WEIGHTS = Path("weights/sections.npz")
WAVE = Path("data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz")
# Keep chronology fixed before fitting. Every evaluation interval also has
# a disjoint 4.3 s of preceding dry synthesis for the spatializer.
TRAIN = tuple((a, a + 12) for a in range(0, 217, 72))
TEST = tuple((a, a + 12) for a in range(264, 601, 48))


@dataclass(frozen=True)
class Session:
    name: str
    audio: Path
    cache: Path | None
    train: tuple
    test: tuple


def sessions():
    if file_sha256(CONCERT) != AUDIO_SHA or file_sha256(INITIAL) != LEDGER_SHA:
        raise ValueError("Changed concert recording or first joint ledger")
    yield Session("concert", CONCERT, None, TRAIN, TEST)
    # Only the two historical development excerpts, real recordings 1–4.
    for excerpt in (11, 12):
        for take in range(1, 5):
            [cache] = Path("runs/bsed").glob(f"BSED-{excerpt:02}_{take}_*.npz")
            path = WAVE / (cache.stem + ".wav")
            info = sf.info(path)
            end = (100 * info.frames // info.samplerate) / 100
            if end < 14.3:
                raise ValueError("Not enough time for two passages with independent histories")
            yield Session(f"{excerpt}-{take}", path, cache, ((0.0, 5.0),), ((end - 5.0, end),))


def performance(readback=False):
    base = config()
    return replace(
        base,
        preset="orchestra",
        mode="readback" if readback else "performance",
        toggles=replace(base.toggles, phrase_timing=False),
    )


def _score(session):
    if session.cache is None:
        return Score.load(INITIAL)
    with np.load(session.cache) as archive:
        if str(archive["sha256"]) != file_sha256(session.audio):
            raise ValueError("Waveform does not match the cached listening pass")
        d = {
            k: archive[k]
            for k in (
                "meta",
                "prob",
                "hidden",
                "emb",
                "shape",
                "repair",
                "beat",
                "env",
                "drum",
                "instruments",
            )
        }
    with np.load(WEIGHTS) as weights:
        events = original(d, dict(weights))
    clock = infer({"beat": d["beat"], "env": d["env"]}, events)
    return arrange(events, clock)


def _cache(path, take):
    metadata = {
        "rosters": {k: [p.to_dict() for p in players] for k, players in take.rosters.items()},
        "origin": take.origin,
        "preroll": take.preroll,
        "sample_rate": take.sample_rate,
        "score_sha256": take.score_sha256,
        "master_gain": take.master_gain,
    }
    np.savez_compressed(
        path, meta=json.dumps(metadata, sort_keys=True, allow_nan=False), **take.stems
    )


def load_take(path):
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["meta"]))
        info["rosters"] = {
            k: tuple(PlayerSpec(**p) for p in group) for k, group in info["rosters"].items()
        }
        stems = {p: data[p] for p in data.files if p != "meta"}
    return DryTake(stems, **info)


def build(job):
    session, root = job
    start = time.monotonic()
    dest = root / session.name
    dest.mkdir(parents=True)
    score = _score(session)
    score.save(dest / "score.json")
    digest = score_digest(score)
    for j, (a, b) in enumerate(session.train):
        take = dry(score, performance(), start_s=a, end_s=b)
        if take.score_sha256 != digest:
            raise ValueError("Changed score")
        _cache(dest / f"dry{j}.npz", take)
    row = {
        "name": session.name,
        "events": len(score.notes),
        "chairs": len(score.chairs),
        "players": len(take.stems),
        "score_sha256": digest,
        "elapsed_s": time.monotonic() - start,
        "audio": str(session.audio),
        "train": session.train,
        "test": session.test,
        **stats(),
    }
    print(session.name, len(score.notes), round(row["elapsed_s"], 1), flush=True)
    return row


def prepare(dest, workers):
    recordings = list(sessions())
    inputs = [INITIAL, WEIGHTS]
    expected = ["index.json"]
    for s in recordings:
        inputs.append(s.audio)
        if s.cache is not None:
            inputs.append(s.cache)
        expected.append(f"{s.name}/score.json")
        expected.extend(f"{s.name}/dry{i}.npz" for i in range(len(s.train)))
    for path in [
        "symphony/desks",
        "symphony/quantize",
        "orchestra/evidence",
        "orchestra/notation",
        "orchestra/pulse",
        "experiments/sections/detect",
        "experiments/sections/context",
        "experiments/sections/pool",
        "experiments/quartet/clock",
        "experiments/duet/pulse",
        "experiments/duet/score",
    ]:
        inputs.append(Path(path + ".py"))
    for package in ("conductor", "metre"):
        inputs.extend(sorted(Path("experiments", package).glob("*.py")))
    settings = {
        "config": performance().to_dict(),
        "workers": workers,
        "windows": {s.name: [s.train, s.test] for s in recordings},
        "status": "recording-conditioned development",
    }
    run = freeze(dest, inputs, expected, scripts=["recording"], settings=settings)
    jobs = [(s, dest / "files") for s in recordings]
    with ProcessPoolExecutor(workers) as pool:
        report = list(pool.map(build, jobs))
    dump(dest / "files/index.json", report)
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=REAL)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    prepare(args.dest, args.workers)
