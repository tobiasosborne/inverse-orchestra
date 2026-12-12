"""Audition a genuine written edit while keeping the fitted performance controls fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from orchestra.parts import PARTS

from .audio import offsets, replay


def alter(a, site, row=None, transpose=0, extend=0, part=None, mute=False):
    found = np.flatnonzero(a["site_ids"] == site)
    if len(found) != 1:
        raise ValueError(f"Site {site} is not sounding")
    i = found[0]
    if row is not None:
        a["notes"][i] = row[:4]
        a["gate"][i] = row[9]
        a["deviation"][i] = offsets(
            a["notes"][i : i + 1], row[None, 7:9], a["grid"], a["gate"][i : i + 1]
        )[0]
    a["notes"][i, 3] += transpose
    a["notes"][i, 1] += extend
    if part is not None:
        a["notes"][i, 2] = part
    if mute:
        a["amplitudes"][i] = 0.0
    start, end, k, p = a["notes"][i]
    if (
        start < 0
        or end <= start
        or end > a["bars"][-1]
        or k not in range(len(PARTS))
        or p not in range(128)
    ):
        raise ValueError("Edited note outside score range")


def audition(folder, site, output, previous=False, **kw):
    z = dict(np.load(folder / "posterior.npz"))
    old = z["before"][site]
    if previous:
        if old < 0:
            kw["mute"] = True
        else:
            kw["row"] = z["rows"][old]
    x, sr = replay(folder / "performance.npz", lambda a: alter(a, site, **kw))
    gain = json.loads((folder / "search.json").read_text())["playback_gain"]
    sf.write(output, x * min(gain, 0.96 / max(0.001, float(np.max(abs(x))))), sr, subtype="PCM_24")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("site", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--transpose", type=int, default=0)
    p.add_argument("--extend", type=int, default=0)
    p.add_argument("--part", type=int)
    p.add_argument("--previous", action="store_true")
    p.add_argument("--mute", action="store_true")
    audition(**vars(p.parse_args()))
