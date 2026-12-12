"""Generate and seal the four quartet readings before releasing any answer scores."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from experiments.counterpoint.reading import ARMS, SETTINGS, clocks, decode
from experiments.provenance import begin_run, verify_run
from experiments.provenance.cache import CacheKey
from experiments.quartet.export import QuartetEdition, export, validator

from .counterpoint_data import AUDIO, OUT, PANEL, PANEL_HASH, RECEIPT, REFERENCES, cache, load
from .quartet_data import digest, dump
from .quartet_round import decoder, model_info, model_path, source

RANKER = Path("outputs/conductor/study/learned.npz")
PRED = OUT / "predictions"


def paths():
    code = [Path(k) for k in source()]
    code.extend(
        [
            Path("benchmarks/counterpoint.md"),
            Path("scripts/counterpoint_data.py"),
            Path("scripts/counterpoint_round.py"),
            Path("experiments/provenance/cache.py"),
            Path("experiments/provenance/__init__.py"),
        ]
    )
    for folder in ("experiments/conductor", "experiments/counterpoint"):
        code.extend(sorted(Path(folder).glob("*.py")))
    return code


def catalogue():
    if digest(PANEL) != PANEL_HASH:
        raise ValueError("Wrong audio panel")
    return json.loads(PANEL.read_text())


@lru_cache(maxsize=1)
def evidence():
    return cache()


def inputs(keys):
    model_info(False)
    bank = evidence()
    index = json.loads(RECEIPT.read_text())
    if (
        index["bundle"] != bank.bundle_sha256
        or index["panel"] != PANEL_HASH
        or set(index["inputs"]) != set(keys)
    ):
        raise ValueError("Stale quartet observations")
    files = [
        *paths(),
        PANEL,
        RECEIPT,
        RANKER,
        model_path(False),
        model_path(False).with_suffix(".json"),
    ]
    for h in keys:
        wav = AUDIO / (h + ".wav")
        view = bank.path(CacheKey(h, bank.bundle_sha256))
        if digest(wav) != h or digest(view) != index["inputs"][h]:
            raise ValueError("Changed audio or feature file")
        files.extend([wav, view])
    return files


def infer(key):
    """The worker sees an audio digest, never the corresponding catalogue entry."""
    d, edge = load(evidence(), key)
    model = decoder(False)
    try:
        grids = clocks(d, model, RANKER)
        alternative_error = None
    except Exception as exc:  # noqa: BLE001 - protect the original controls from a failed alternative
        grids = (None, None)
        alternative_error = repr(exc)
    failed = {}
    for arm in ARMS:
        dest = PRED / key / arm
        record = {"input": key, "method": arm}
        try:
            if alternative_error:
                if arm in ("rhythm", "both"):
                    raise ValueError(alternative_error)
                if grids[0] is None:
                    grids = (model.original.rank(d)[0][0], None)
            score, ledger, path, details = decode(arm, d, edge, model, grids)
            file = dest / "score.musicxml"
            out = export(QuartetEdition(score, path, d["env"]), ledger, file)
            record.update(out, xml=digest(file), times=path.times.tolist(), **details)
        except Exception as exc:  # noqa: BLE001 - a missing predicted score receives zero credit
            failed[arm] = record["failure"] = repr(exc)
        dump(dest / "record.json", record)
    return failed


def run(workers=6):
    if OUT.exists() or REFERENCES.exists():
        raise FileExistsError("Keep the original attempt")
    keys = sorted({r["sha256"] for r in catalogue()})
    validator()
    lock = begin_run(
        Path.cwd(),
        OUT,
        inputs=inputs(keys),
        outputs=[PRED / k / arm / "record.json" for k in keys for arm in ARMS],
        output_dirs=[PRED],
        settings={
            "methods": list(ARMS),
            "configuration": SETTINGS,
            "primary": "both",
            "clock": digest(RANKER),
        },
    )
    print("Freeze", lock.freeze_digest, flush=True)
    t = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, failed in enumerate(pool.map(infer, keys), 1):
            if failed or not i % 20 or i == len(keys):
                print("Scored", i, len(keys), round(time.monotonic() - t, 1), failed, flush=True)
    proof = lock.seal()
    verify(proof)
    print("Prediction seal", proof, flush=True)


def verify(seal):
    verify_run(Path.cwd(), OUT, seal)
    records = catalogue()
    for key in {r["sha256"] for r in records}:
        for arm in ARMS:
            dest = PRED / key / arm
            r = json.loads((dest / "record.json").read_text())
            if r["method"] != arm or r["input"] != key:
                raise ValueError("Wrong arm or audio")
            if "failure" not in r and r["xml"] != digest(dest / "score.musicxml"):
                raise ValueError("Incorrect XML digest")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    run(p.parse_args().workers)
