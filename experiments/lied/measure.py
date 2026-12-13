"""Frame and event agreement with the semi-automatic audio-note annotations."""

import csv
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from experiments.singing import FPS


@dataclass(frozen=True)
class Reference:
    voice: np.ndarray
    piano: np.ndarray

    @classmethod
    def load(cls, path):
        parts = {"voice": [], "piano": []}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f, delimiter=";"):
                a, b, p = float(row["start"]), float(row["end"]), int(row["pitch"])
                if not (np.isfinite([a, b]).all() and b >= a and 1 <= p <= 127):
                    raise ValueError(f"Bad note in {path}")
                parts[row["instrument"]].append((a, b, p))
        return cls(
            *(
                np.array(sorted(rows, key=lambda x: (x[0], -x[2])), float).reshape(-1, 3)
                for rows in parts.values()
            )
        )

    def frames(self, length):
        times = np.arange(length) / FPS
        voice = np.zeros(length, np.int32)
        keys = np.zeros(length, bool)
        for notes, target in ((self.voice, voice), (self.piano, keys)):
            # Later vocal attacks overwrite earlier ones. A lower pitch wins a tie.
            for (i, j), p in zip(np.searchsorted(times, notes[:, :2]), notes[:, 2], strict=True):
                target[i:j] = int(p)
        return voice, keys


def matches(ref, pred, tol=0.12, offset=False):
    if not len(ref) or not len(pred):
        return 0
    i, j = np.where(np.abs(ref[:, 0, None] - pred[None, :, 0]) <= tol + 1e-8)
    keep = ref[i, 2] == pred[j, 2]
    if offset:
        allowed = np.maximum(0.16, 0.2 * (ref[i, 1] - ref[i, 0]))
        keep &= np.abs(ref[i, 1] - pred[j, 1]) <= allowed + 1e-8
    graph = csr_matrix((np.ones(int(keep.sum())), (i[keep], j[keep])), shape=(len(ref), len(pred)))
    return int(np.sum(maximum_bipartite_matching(graph) != -1))


def count(ref, pitch, notes):
    if pitch.ndim != 1 or not np.isfinite(pitch).all() or notes.ndim != 2 or notes.shape[1] != 4:
        raise ValueError("Invalid prediction shape")
    if not (
        np.isfinite(notes).all()
        and np.all(notes[:, 1] > notes[:, 0])
        and np.all(notes[:, 2] == np.round(notes[:, 2]))
    ):
        raise ValueError("Invalid predicted note")
    gold, keyboard = ref.frames(len(pitch))
    actual, found = gold > 0, pitch > 0
    joint = actual & found
    piano = keyboard & ~actual
    return {
        "frames": len(gold),
        "voiced": int(actual.sum()),
        "detected": int(found.sum()),
        "common": int(joint.sum()),
        "correct": int((joint & (abs(gold - pitch) <= 0.5)).sum()),
        "piano_only": int(piano.sum()),
        "piano_false": int((piano & found).sum()),
        "reference_notes": len(ref.voice),
        "predicted_notes": len(notes),
        "attacks": matches(ref.voice, notes),
        "strict": matches(ref.voice, notes, 0.05),
        "holds": matches(ref.voice, notes, offset=True),
    }


def rates(c):
    nf = max(c["voiced"] + c["detected"], 1)
    nn = max(c["reference_notes"] + c["predicted_notes"], 1)
    return {
        "pitch_f1": 2 * c["correct"] / nf,
        "voice_f1": 2 * c["common"] / nf,
        "conditional": c["correct"] / max(1, c["common"]),
        "piano_false_rate": c["piano_false"] / max(1, c["piano_only"]),
        "attack_f1": 2 * c["attacks"] / nn,
        "strict_f1": 2 * c["strict"] / nn,
        "hold_f1": 2 * c["holds"] / nn,
    }


def summarize(trials):
    """Pool within songs. Give each composition equal weight."""

    def grouped(key):
        groups = defaultdict(list)
        for row in trials:
            groups[str(row[key]) if key else "all"].append(row["counts"])
        result = {}
        for name, entries in groups.items():
            pooled = {k: sum(r[k] for r in entries) for k in entries[0]}
            result[name] = {"counts": pooled, "rates": rates(pooled)}
        return result

    songs = grouped("song")
    macro = {
        k: float(np.mean([item["rates"][k] for item in songs.values()]))
        for k in next(iter(songs.values()))["rates"]
    }
    return {
        "macro": macro,
        "by_song": songs,
        "by_performance": grouped("performance"),
        "total": grouped(None)["all"],
    }
