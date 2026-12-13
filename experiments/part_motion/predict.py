"""Calibrated movement of section evidence, without moving a single pitch or time."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import expit

from experiments.sections.detect import select
from orchestra.parts import NTRAIN

from .links import GROUPS, LOCAL, Track, features, odds

ARMS = (
    "single",
    *GROUPS,
    "sham",
    "labels",
    "local_labels",
    "three",
    "assisted",
)
VERSION = "inverse-orchestra/part-motion-1"


@dataclass(frozen=True)
class Model:
    name: str
    columns: tuple
    mean: tuple
    scale: tuple
    weight: tuple

    def __post_init__(self):
        if (
            self.name not in GROUPS
            or tuple(self.columns) != GROUPS[self.name]
            or any(len(x) != len(self.columns) for x in (self.mean, self.scale, self.weight))
            or not np.isfinite(np.array([self.mean, self.scale, self.weight])).all()
            or np.min(self.scale) <= 0
        ):
            raise ValueError("Invalid line correction")

    def record(self):
        return asdict(self)

    def correction(self, fields, *, sham=False):
        def field(name):
            x = fields[name]
            if sham and name not in LOCAL:
                return np.roll(x, max(1, len(x) // 3), axis=0)
            return x

        x = np.stack([field(c) for c in self.columns], axis=2)
        z = ((x - self.mean) / self.scale).clip(-5, 5)
        return (z @ self.weight).clip(-2.5, 2.5)


def adjust(track, change):
    if change.shape != track.scores.shape or not np.isfinite(change).all():
        raise ValueError("One finite correction is required per section and proposal")
    return np.where(track.allowed & (change != 0), expit(odds(track.scores) + change), track.scores)


def slots(track: Track, original):
    """Check that the original pitched inventory is exactly reproducible."""
    if original.ndim != 2 or original.shape[1] != 6 or not np.isfinite(original).all():
        raise ValueError("Malformed event rows")
    core = original[original[:, 3] < NTRAIN]
    parts = core[:, 3:5].astype(int)
    pairs = {(i, s) for s, i in parts}
    if (
        len(pairs) != len(core)
        or not np.array_equal(parts, core[:, 3:5])
        or pairs != set(select(track.notes, track.scores, 0.25))
        or not np.array_equal(track.notes[parts[:, 1]], core[:, :3])
        or not np.array_equal(track.scores[parts[:, 1], parts[:, 0]], core[:, 5])
    ):
        raise ValueError("The original proposal inventory or scores changed")
    return pairs


def assign(track, prior, scores):
    """Keep the original capacity per pitch onset, with ambiguous repeats locked."""
    grouped = {}
    for i, k in prior:
        grouped.setdefault(i, set()).add(k)
    ids = np.array(sorted(grouped), dtype=int)
    t, _, p = track.notes[ids].T
    allowed = track.allowed
    for j, i in enumerate(ids):
        prev = grouped[i]
        if np.count_nonzero((abs(t - t[j]) < 0.067) & (p == p[j])) > 1:
            yield from ((i, k) for k in sorted(prev))
            continue
        row = np.where(allowed[i] | np.isin(np.arange(NTRAIN), list(prev)), scores[i], -1.0)
        # Keep the original label on exact ties.
        order = sorted(range(NTRAIN), key=lambda k: (-row[k], k not in prev, k))
        yield from ((i, k) for k in order[: len(prev)])


def decode(track, source, scores, *, fixed=None):
    if fixed is None:
        places = select(track.notes, scores, 0.25)
    else:
        places = assign(track, fixed, scores)
    core = [[*track.notes[i], k, i, scores[i, k]] for i, k in places]
    rows = np.vstack((np.asarray(core, dtype=float).reshape(-1, 6), source[source[:, 3] >= NTRAIN]))
    return rows[np.lexsort((rows[:, 3], rows[:, 2], rows[:, 0]))]


def predict(bundle, track, single, paired_scores, three):
    if bundle["version"] != VERSION or set(bundle["models"]) != set(GROUPS):
        raise ValueError("Unexpected line model")
    paired = Track(track.notes, track.support, paired_scores)
    prior = slots(track, single)
    slots(paired, three)
    tables = {"single": single, "three": three}
    fields = features(track)
    for name in (*GROUPS, "sham"):
        method = "both" if name == "sham" else name
        model = Model(**bundle["models"][method])
        if model.name != method:
            raise ValueError("Model control mismatch")
        correction = model.correction(fields, sham=name == "sham")
        p = adjust(track, correction)
        tables[name] = decode(track, single, p)
        if name in ("local", "both"):
            fixed = decode(track, single, p, fixed=prior)
            if not np.array_equal(fixed[:, [0, 1, 2, 4]], single[:, [0, 1, 2, 4]]):
                # Multiple labels at exactly the same time and pitch may reorder rows.
                def timeline(a):
                    return sorted(map(tuple, a[:, [0, 1, 2, 4]]))

                if timeline(fixed) != timeline(single):
                    raise ValueError("Changed pitch inventory under fixed relabeling")
            tables["labels" if name == "both" else "local_labels"] = fixed
        if name == "both":
            tables["assisted"] = decode(paired, three, adjust(paired, correction))
    if set(tables) != set(ARMS):
        raise ValueError("Missing comparison")
    return tables
