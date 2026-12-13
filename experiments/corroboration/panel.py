"""Checked access to recording-only evidence and one or three other takes."""

import json
from pathlib import Path

import numpy as np

from experiments.bridge.sync import Match
from experiments.provenance import verify_run

from .pairs import Partner

GATE = Path("runs/bridge/gate")
GATE_SEAL = "0b62a2ea0d4691fde0f5c206ead25ab57cdc2c55ad3609473c26b5a9248a6c3a"


def inputs():
    return [
        GATE / "gate.json",
        GATE / "paths.npz",
        GATE / "seal.json",
        "experiments/bridge/sync.py",
        "experiments/performances/warp.py",
        "scripts/bridge_controls.py",
        *Path("experiments/corroboration").glob("*.py"),
        *Path("experiments/sections").glob("*.py"),
        *Path("experiments/provenance").glob("*.py"),
        "orchestra/evidence.py",
        "orchestra/parts.py",
        "scripts/sections_audio.py",
        "symphony/score.py",
    ]


def routes(keys):
    """Import only time paths whose two anonymous recordings are requested."""
    checked = verify_run(Path.cwd(), GATE, GATE_SEAL)
    if {str(GATE / s) for s in ("gate.json", "paths.npz")} - checked.keys():
        raise ValueError("Incomplete alignment archive")
    rows = json.loads((GATE / "gate.json").read_bytes())
    result = {}
    with np.load(GATE / "paths.npz", allow_pickle=False) as data:
        for r in rows:
            a, b = r["left"], r["right"]
            if a not in keys or b not in keys or r["kind"] != "matched":
                continue
            if (a, b) in result or (b, a) in result or a == b:
                raise ValueError("Duplicate pairing")
            t, s, w = data[str(r["index"])].T
            if (
                not len(t)
                or not np.isfinite(t + s + w).all()
                or np.any(np.diff(t) <= 0)
                or np.any(np.diff(s) <= 0)
            ):
                raise ValueError("Invalid pair alignment")
            record = Match(t, s, w, r["transpose_right"], r["accepted"])
            result[a, b] = record
            result[b, a] = record.reversed()
    return result


def partners(keys, index, tables, matches):
    """Return one predetermined companion first, then the other two renditions."""
    if len(keys) % 4 or len(set(keys)) != len(keys):
        raise ValueError("Expected distinct quartets")
    here = keys[index]
    for mask in (1, 2, 3):
        other = keys[index ^ mask]
        yield Partner(other, tables[other], matches[here, other])
