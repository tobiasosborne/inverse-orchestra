"""Write the duet drafts from frozen estimates, before opening evaluation references."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from lxml import etree

from experiments.duet.score import arrange
from experiments.duet.write import count_events, ledger, playback, write
from experiments.quartet.export import validator

from .duet_data import CACHE, GRADING, dump, sha
from .duet_round import folder, verify


def code():
    paths = [Path("experiments/duet") / (k + ".py") for k in ("pulse", "score", "write")]
    paths.extend(
        [
            Path("scripts/duet_score.py"),
            Path("benchmarks/duet-notation.md"),
            Path("orchestra/export.py"),
            Path("orchestra/notation.py"),
            Path("edition/notation.py"),
        ]
    )
    return {str(p): sha(p) for p in paths}


def publish(d, events, dest):
    draft = arrange(d, events)
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "score.musicxml"
    write(draft, file)
    validator().assertValid(etree.parse(str(file)))
    if count_events(file) != Counter(ledger(draft)):
        raise ValueError("Score and ledger disagree")
    playback(draft, dest / "playback.mid")
    return {
        "bars": draft.bars.tolist(),
        "beats": draft.reading.beats.tolist(),
        "downbeats": draft.reading.down.tolist(),
        "meter": draft.reading.meter,
        "pickup": draft.pickup,
        "key": draft.key,
        "mode": draft.mode,
        "events": ledger(draft),
        "musicxml": sha(file),
        "midi": sha(dest / "playback.mid"),
    }


def convert(args):
    out, key = args
    dest = out / "notation" / key
    with np.load(out / "predictions" / (key + ".npz")) as f:
        events = f["fusion"]
    with np.load(CACHE / (key + ".npz")) as f:
        d = dict(f)
    try:
        log = publish(d, events, dest)
    except Exception as exc:  # noqa: BLE001 - preserve every failure
        log = {"failure": str(exc), "trace": traceback.format_exc()}
    dump(dest / "ledger.json", log)
    print(key[:9], log.get("failure", "ok"), flush=True)


def digests(out):
    return {str(p.relative_to(out)): sha(p) for p in (out / "notation").rglob("*") if p.is_file()}


def score(role):
    start = time.monotonic()
    out = folder(role)
    seal = verify(role)
    if (out / "notation").exists() or GRADING.exists():
        raise FileExistsError("Preserve first predictions")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise RuntimeError("Commit or isolate changes first")
    validator()
    freeze = {
        "source": code(),
        "seal": sha(out / "seal.json"),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    dump(out / "notation" / "freeze.json", freeze)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(convert, [(out, k) for k in seal["files"]]))
    if freeze["source"] != code():
        raise ValueError("Notation changed")
    dump(out / "written.json", {"files": digests(out), "seconds": time.monotonic() - start})
    print("Written seal", sha(out / "written.json"))


def archived_runner(freeze):
    """Earlier seals used an absolute runner path. Verify its historical blob."""
    current = code()
    recorded = dict(freeze["source"])
    runner = "scripts/duet_score.py"
    for filename in list(recorded):
        path = Path(filename)
        if path.is_absolute() and path.parts[-2:] == ("scripts", "duet_score.py"):
            if runner in recorded:
                raise ValueError("Duplicate runner")
            recorded[runner] = recorded.pop(filename)
    if current == recorded:
        return False
    old = recorded.pop(runner, None)
    current.pop(runner)
    revision = freeze["git"]
    if current != recorded or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Inference source changed")
    source = subprocess.check_output(["git", "show", revision + ":" + runner])
    if hashlib.sha256(source).hexdigest() != old:
        raise ValueError("Historical runner hash mismatch")
    return True


def reproduce(args):
    out, key = args
    with tempfile.TemporaryDirectory() as name:
        dest = Path(name)
        with np.load(out / "predictions" / (key + ".npz")) as f:
            events = f["fusion"]
        with np.load(CACHE / (key + ".npz")) as f:
            log = publish(dict(f), events, dest)
        dump(dest / "ledger.json", log)
        for file in ("ledger.json", "score.musicxml", "playback.mid"):
            if sha(dest / file) != sha(out / "notation" / key / file):
                raise ValueError("Replayed score changed")


def check(role):
    seal = verify(role)
    out = folder(role)
    record = json.loads((out / "written.json").read_text())
    freeze = json.loads((out / "notation" / "freeze.json").read_text())
    if freeze["seal"] != sha(out / "seal.json"):
        raise ValueError("Initial state changed")
    if record["files"] != digests(out):
        raise ValueError("Notation files changed")
    for key in seal["files"]:
        if not (out / "notation" / key / "ledger.json").exists():
            raise ValueError("Missing notation")
    if archived_runner(freeze):
        validator()
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(reproduce, [(out, k) for k in seal["files"]]))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("write", "check"))
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    (score if args.step == "write" else check)("dev" if args.dev else "test")
