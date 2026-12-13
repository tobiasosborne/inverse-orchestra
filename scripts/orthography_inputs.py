"""Read anonymous pitch and timing tables. Simulate paired transcription errors."""

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.orthography.evidence import Evidence
from experiments.provenance import _read_record, file_sha256

CONDITIONS = ("clean", "disturbed", "thin")


def signed(root, digest):
    seal = _read_record(root / "seal.json", digest)
    if Path(seal["run"]) != root.resolve().relative_to(Path.cwd()):
        raise ValueError("Unexpected symbolic directory")
    return seal["outputs"]


def checked(outputs, path):
    key = path.resolve().relative_to(Path.cwd()).as_posix()
    if file_sha256(path) != outputs[key]:
        raise ValueError("Altered input")
    return path


def subset(root, digest, partitions):
    manifest = signed(root, digest)
    rows = json.loads(checked(manifest, root / "panel.json").read_text())["records"]
    return [r for r in rows if "exclude" not in r and r["role"] in partitions]


def material(source):
    with np.load(source, allow_pickle=False) as data:
        return data["meter"], data["notes"]


def simulate(meter, notes, condition):
    """Keep provenance indices for evaluation only. The reader receives Evidence."""
    n = len(notes)
    idx = np.arange(n)
    starts, ends, pitch, desk = notes.T
    x = np.column_stack([notes, (ends - starts) / 48, np.ones(n)])
    if condition == "clean":
        return Evidence(meter, x), idx
    if condition not in CONDITIONS:
        raise ValueError("Unknown observation type")
    seed = hashlib.sha256(notes[:, :2].astype("<i4").tobytes()).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], "big") ^ 1168)
    thin = condition == "thin"
    # Coherent loss of a source tests a different failure from independent errors.
    keep = rng.random(n) > (0.20 if not thin else 0.28)
    if thin and len(np.unique(desk)) > 1:
        deepest = min(np.unique(desk), key=lambda d: np.median(pitch[desk == d]))
        keep &= desk != deepest
    # Position and gate errors are independent of all key and spelling decisions.
    move = rng.random(n) < 0.18
    timing = rng.choice([-6, -3, 3, 6], n) * move
    length_altered = rng.random(n) < 0.24
    length = np.maximum(1, ends - starts + rng.choice([-6, -3, 3, 6], n) * length_altered)
    end = int(meter[:, 2].sum())
    x[:, 0] = np.clip(starts + timing, 0, end - 1)
    x[:, 1] = np.minimum(end, x[:, 0] + length)
    wrong = rng.random(n) < (0.16 if thin else 0.08)
    x[wrong, 2] += rng.choice([-12, -2, -1, 1, 2, 12], wrong.sum())
    x[:, 4] *= np.exp(rng.normal(-0.18, 0.34, n))
    x[:, 5] = rng.uniform(0.52, 1.0, n)
    gen = rng.random(n) < (0.32 if thin else 0.19)
    extra = x[gen].copy()
    extra[:, 2] += rng.choice([-12, -7, -5, -2, 1, 5, 7, 12, 19], len(extra))
    extra[:, 5] = rng.uniform(0.28, 0.92, len(extra))
    if thin:
        x[:, 5] = 1.0
        extra[:, 5] = 1.0
    heard = np.vstack([x[keep], extra])
    heard[:, 2] = heard[:, 2].clip(21, 108)
    trace = np.r_[idx[keep], np.full(len(extra), -1)]
    order = np.argsort(heard[:, 0], kind="stable")
    return Evidence(meter, heard[order]), trace[order]
