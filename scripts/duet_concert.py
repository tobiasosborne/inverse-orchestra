"""Perform a new violin and piano MIDI using a small bank from a different mixture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.duet.concert import RATE, events, perform

BASE = Path("outputs/duet")


def render(bank, score, dest, plan=None):
    if dest.suffix.lower() != ".wav":
        raise ValueError("Choose a WAV destination")
    rows, step = events(score)
    with np.load(bank, allow_pickle=False) as archive:
        audio, trace = perform(dict(archive), rows, step, plan=plan)
    if not np.isfinite(audio).all() or len(rows) != len(trace):
        raise ValueError("Invalid performance")
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest, audio, RATE, subtype="PCM_24")
    report = {
        "bank": hashlib.sha256(bank.read_bytes()).hexdigest(),
        "midi": hashlib.sha256(score.read_bytes()).hexdigest(),
        "wave": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "seconds": len(audio) / RATE,
        "notes": len(trace),
        "unheard": sum(not r["observed"] for r in trace),
        "events": trace,
    }
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in report.items() if k != "events"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BASE / "replay/players.npz")
    parser.add_argument("--midi", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    direction = None
    if args.midi is None:
        from .wind_play import DIRECTION

        direction = [(bar / 24, ratio, offset) for bar, ratio, offset in DIRECTION]
    elif args.out is None:
        parser.error("Choose an --out WAV path for a different score")
    render(
        args.bank,
        args.midi or BASE / "night-ferry/night-ferry.mid",
        args.out or BASE / "night-ferry/night-ferry.wav",
        direction,
    )
