"""Access only the signed chamber observations, acoustic attacks and seed clocks."""

import json
from functools import lru_cache
from pathlib import Path

from experiments.chamber.listening import Listening
from experiments.conductor import Clock
from experiments.provenance import file_sha256
from experiments.provenance.cache import CacheKey
from symphony.score import Score

ROOT = Path("runs/metre-rank")
OUT = Path("outputs/metre-rank")
SIGNED = {
    "crossfit": "ec7a6c282758118c095e32253ebb9b1e69aab5c9b692543949dd7db0b2172c6b",
    "first": "3dc5c9703cbfd0731542e4f6eb3c025109a3eed3fae86476c85c4ed030471a2a",
}


@lru_cache
def bank():
    return Listening().bank


def catalog():
    """Index by recording digest. Check each observation against the original run."""
    sources = {}
    for folder, seal in SIGNED.items():
        path = Path("outputs/chamber") / folder / "seal.json"
        if file_sha256(path) != seal:
            raise ValueError(f"Original chamber seal changed in {folder}")
        original = json.loads(path.read_bytes())["outputs"]
        for name in original:
            if not name.endswith("/unisons/ledger.json"):
                continue
            ledger = Path(name)
            attempt = ledger.parents[1] / "attempt.json"
            key = attempt.parent.name
            for file in (ledger, attempt):
                if file_sha256(file) != original[str(file)]:
                    raise ValueError(f"Changed original artifact {file}")
            acoustic = bank().path(CacheKey(key, bank().bundle_sha256))
            if file_sha256(acoustic) != json.loads(attempt.read_bytes())["evidence"]:
                raise ValueError(f"Changed acoustic evidence {key}")
            sources[key] = (ledger, attempt, acoustic)
    if len(sources) != 34:
        raise ValueError("Expected 34 frozen recordings")
    return sources


def listen(key, source):
    ledger, attempt, _ = source
    data = bank().load(CacheKey(key, bank().bundle_sha256))
    if data is None:
        raise FileNotFoundError("Prepare original acoustic observations first")
    seed = json.loads(attempt.read_bytes())["clocks"]["chamber"]["selected"]
    return {k: data[k] for k in ("beat", "env")}, Score.load(ledger).attacks, Clock.from_dict(seed)


def inputs(sources):
    return [
        Path(__file__),
        "experiments/conductor/acoustics.py",
        "experiments/conductor/clock.py",
        "experiments/chamber_meter/evidence.py",
        "experiments/chamber_meter/timing.py",
        "experiments/chamber/listening.py",
        "symphony/score.py",
        *sorted(Path("experiments/metre_rank").glob("*.py")),
        *(Path("outputs/chamber") / folder / "seal.json" for folder in SIGNED),
        *(p for paths in sources.values() for p in paths),
    ]


def dump(path, values):
    with path.open("x") as f:
        json.dump(values, f, sort_keys=True, allow_nan=False)
        f.write("\n")
