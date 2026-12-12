"""One common acoustic proposal table for all chamber comparisons."""

from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.provenance import file_sha256
from experiments.provenance.cache import AudioCache
from experiments.resonance import Calibration, describe
from experiments.resonance.observe import BANK
from experiments.sections.views import PRIMARY, SHIFTS, Views

PASSES = (PRIMARY, *SHIFTS)


def align(a, b, tolerance=0.060):
    """Match pitch and attack time once in each view, preserving close repetitions.

    First maximize the number of matches, then minimize the absolute lag.
    Reversed shifts are already in concert pitch and in the original timebase.
    """
    from scipy.optimize import linear_sum_assignment

    indices = np.full(len(a), -1, int)
    for pitch in np.intersect1d(a[:, 2], b[:, 2]):
        i, j = np.flatnonzero(a[:, 2] == pitch), np.flatnonzero(b[:, 2] == pitch)
        cost = abs(a[i, 0, None] - b[j, 0])
        x, y = linear_sum_assignment(
            np.where(cost <= tolerance, cost, 1 + tolerance * min(len(i), len(j)))
        )
        good = cost[x, y] <= tolerance
        indices[i[x[good]]] = j[y[good]]
    return indices


def proposals(blocks):
    """The native repaired notes remain the time, pitch and multiplicity control."""
    main = blocks[0]
    active = np.flatnonzero(main["repair"] > 0)
    active = active[np.lexsort((main["meta"][active, 2], main["meta"][active, 0]))]
    if not len(active):
        raise ValueError("No repaired note candidates")
    notes = main["meta"][active, :3].astype(float)
    names = main["instruments"]
    n = len(notes)
    hits = np.zeros((n, len(blocks)), bool)
    stats = np.zeros((n, len(blocks), 5), np.float32)
    votes = np.zeros((n, len(blocks), len(names)), np.float32)
    embedding = np.zeros((n, len(blocks), main["emb"].shape[1]), np.float32)
    for j, d in enumerate(blocks):
        if str(d["sha256"]) != str(main["sha256"]) or not np.array_equal(d["instruments"], names):
            raise ValueError("Unrelated observation tables")
        other = np.flatnonzero(d["repair"] > 0)
        if not len(other):
            continue
        if j == 0:
            row, idx = np.arange(n), active
        else:
            mapping = align(notes, d["meta"][other, :3])
            row = np.flatnonzero(mapping >= 0)
            idx = other[mapping[row]]
        hits[row, j] = True
        votes[row, j] = d["prob"][idx]
        embedding[row, j] = d["emb"][idx]
        meta = d["meta"][idx]
        stats[row, j] = np.column_stack(
            [
                meta[:, 0] - notes[row, 0],
                meta[:, 1] - notes[row, 1],
                meta[:, 4],
                d["repair"][idx],
                meta[:, 6],
            ]
        )
    return {
        "notes": notes,
        "observed": hits,
        "stats": stats,
        "names": names,
        "votes": votes,
        "emb": embedding,
        "hidden": main["hidden"][active],
        "shape": main["shape"][active],
        "env": main["env"],
        "beat": main["beat"],
        "meta": main["meta"][active],
    }


class Listening:
    """Bind the primary detector, transformed runs, bank and measurements to the audio."""

    def __init__(self, directory=Path("runs/chamber/evidence")):
        self.views = Views(views=PASSES)
        self.bank = AudioCache(
            Path.cwd(),
            directory,
            source=[
                Path(__file__),
                "experiments/resonance/observe.py",
                "experiments/library/play.py",
                "experiments/library/features.py",
                "orchestra/parts.py",
            ],
            weights=[BANK],
            schema="chamber/measurements-1",
            settings={
                "views": [self.views.banks[v].bundle_sha256 for v in PASSES],
                **{k: version(k) for k in ("scipy", "soundfile", "soxr")},
            },
        )

    def read(self, audio, expected):
        key = self.bank.key(audio)
        if key.audio_sha256 != expected:
            raise ValueError("Changed audio")
        stored = self.bank.load(key)
        if stored is not None:
            return stored
        arrays = proposals([self.views.load(v, expected) for v in PASSES])
        with TemporaryDirectory() as work:
            snapshot = Path(work) / "mix.wav"
            snapshot.write_bytes(audio.read_bytes())
            if file_sha256(snapshot) != expected:
                raise ValueError("Changed audio")
            for name, cfg in (("neutral", Calibration()), ("local", None)):
                measurement = describe(snapshot, arrays["notes"], calibration=cfg)
                arrays[name] = measurement.body
                arrays[name + "_sections"] = measurement.section
            cal = measurement.calibration
            arrays["tuning"] = np.array([cal.cents, cal.width_cents, cal.balance_db, *cal.eq_db])
        self.bank.store(key, arrays)
        return arrays
