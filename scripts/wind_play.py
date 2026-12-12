"""Generate a new performance given just a frozen model and concert-pitch MIDI."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.perform import RATE, perform, read_midi

ROOT = Path("outputs/octet")
# Section boundaries in bars, eighth-note pulse ratios and velocity offsets.
# This map is an artistic choice for Night Ferry. A new MIDI uses its own clock.
DIRECTION = [
    (0, 1.05, -2),
    (2, 0.99, 1),
    (3.75, 1.10, -4),
    (4, 0.98, 0),
    (6, 0.96, 4),
    (8, 1.03, -1),
    (10, 0.98, 3),
    (11.8, 1.16, -5),
    (12, 0.92, 1),
    (14, 0.95, 4),
    (16, 1.03, -3),
    (18, 0.98, 0),
    (20, 0.93, 6),
    (21, 0.99, 0),
    (22, 1.08, -1),
    (23, 1.29, -4),
    (24, 1.90, -8),
]


def play(bank, score, dest, directed=False):
    events, seconds = read_midi(score)
    plan = [(bar / 24, ratio, offset) for bar, ratio, offset in DIRECTION] if directed else None
    with np.load(bank, allow_pickle=False) as archive:
        audio, ledger = perform(dict(archive), events, seconds, plan)
    if len(ledger) != len(events) or not np.isfinite(audio).all():
        raise ValueError("Invalid performance")
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest, audio, RATE, subtype="PCM_24")
    report = {
        "bank": hashlib.sha256(bank.read_bytes()).hexdigest(),
        "midi": hashlib.sha256(score.read_bytes()).hexdigest(),
        "wave": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "seconds": len(audio) / RATE,
        "notes": len(events),
        "unheard": sum(not n["observed_pitch"] for n in ledger),
        "outside": sum(n["outside"] for n in ledger),
        "conductor": plan,
        "hall_seconds": 1.55,
        "seed": 617,
        "events": ledger,
    }
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in report.items() if k not in ("events", "conductor")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=ROOT / "winds.npz")
    parser.add_argument("--midi", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.midi is not None and args.out is None:
        parser.error("Choose an --out WAV path for a different score")
    play(
        args.bank,
        args.midi or ROOT / "night-ferry.mid",
        args.out or ROOT / "night-ferry.wav",
        args.midi is None,
    )
