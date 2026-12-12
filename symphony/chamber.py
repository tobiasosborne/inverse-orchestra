"""Chamber inference from one anonymous waveform, with an optional player list."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments import beating, chamber_meter, conductor
from experiments.chamber.length import interpret
from experiments.chamber.trajectory import chairs
from experiments.provenance import file_sha256

from .placement import place

BANK = Path("runs/library/bank.npz")
MODEL = Path("runs/chamber/fit/reader.npz")
DIGEST = "8893c9d1c163bdb14e02421f613f659e26188919cdaa2c7ec790ce1e43ac2151"
ANONYMOUS = ("audio", "audio_native")
ASSISTED = (
    "native",
    "independent",
    "trajectory",
    "lines",
    "shared",
    "other",
    "permuted",
    "opening",
    "adapted",
    "portfolio",
    "unisons",
)
INVENTORIES = ANONYMOUS + ASSISTED


@dataclass(frozen=True)
class Reading:
    assignment: str
    meter: str = "chamber"
    duration: str = "phrase"


READINGS = {name: Reading(name) for name in INVENTORIES}
READINGS.update(
    baseline=Reading("shared", "conductor"),
    calibration=Reading("adapted", "conductor"),
    old_lengths=Reading("unisons", duration="contact"),
)


def observe(listener, path, key):
    """Measure all pitches together before removing weak candidates or assigning parts."""
    path = Path(path)
    d = listener.read(path, key)
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / ("recording" + path.suffix)
        source.write_bytes(path.read_bytes())
        if file_sha256(source) != key:
            raise ValueError("Recording changed between measurements")
        d["beating"] = beating.measure(source, d["notes"])
    return d


def clocks(d, method):
    acoustic = {"beat": d["beat"], "env": d["env"]}
    if method == "chamber":
        options = chamber_meter.alternatives(acoustic, d["notes"], limit=5)
    elif method == "conductor":
        notes = np.column_stack([d["notes"], np.zeros(len(d["notes"]))])
        options = conductor.alternatives(acoustic, notes, limit=5)
    else:
        raise ValueError("Unknown rhythm reader")
    if not options:
        raise ValueError("No complete score clock")
    return options


def clock_summary(options):
    """Expose close alternatives for review. Margins are uncalibrated ranking differences."""
    margin = float(options[0].score - options[1].score) if len(options) > 1 else None
    return {
        "selected": options[0].as_dict(),
        "margin": margin,
        "review": margin is None or margin < 0.15,
        "alternatives": [
            {
                "score": float(r.score),
                "opening": list(map(int, r.meters[0])),
                "pickup": float(r.pickup),
                "bars": len(r.meters),
                "source": r.source,
            }
            for r in options[1:]
        ],
    }


def write_attacks(events, clock, *, duration="phrase"):
    score, report = place(events, clock, separate_releases=True)
    if duration == "phrase":
        score = interpret(score)
    elif duration != "contact":
        raise ValueError("Unknown duration rule")
    score.validate_evidence(report["tolerance_seconds"])
    return score, report


def infer(d, reader, roster=None):
    """Return one complete score with the alternative roster and pulse hypotheses."""
    if roster is None:
        attacks, hypotheses = reader.anonymous(d)
    else:
        by_method = dict(reader.proposals(d, chairs(roster), controls=False))
        attacks = by_method["unisons"]
        hypotheses = None
    options = clocks(d, "chamber")
    score, placement = write_attacks(attacks, options[0])
    return score, {
        "instrument_hypotheses": hypotheses,
        "rhythm": clock_summary(options),
        "placement": placement,
    }
