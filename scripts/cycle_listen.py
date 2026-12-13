"""An isolated, single-recording rehearsal of the orchestral and taught readers."""

import sys
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.provenance import _write_record, file_sha256
from experiments.sections import trained
from experiments.sections.detect import infer, play_level
from experiments.sections.views import VIEWS, Views
from experiments.selfplay.front import JOINT, table
from experiments.selfplay.listener import Calibrator
from orchestra.parts import PERC
from symphony.movement import PRIMARY, Movement
from symphony.score import Attack, Chair
from symphony.transcribe import edition

from .movement_read import analyze, dump

ARMS = ("single", "pooled", "cut", "replace", "shared_clock")
WAV = Path("inbox/performance.wav")
DEST = Path("predictions")
STUDENT = Path("listener.npz")


def ordered(values):
    return values[np.lexsort((values[:, 3], values[:, 2], values[:, 0]))]


def acoustic(rows, local, env, drums):
    levels = play_level(env)
    result = []
    for a, b, p, k, i, weight in rows:
        if k == PERC:
            continue
        if not (
            i == int(i)
            and 0 <= i < len(local.meta)
            and np.array_equal(local.meta[int(i), :3], [a, b, p])
        ):
            raise ValueError("A student event moved away from its evidence")
        velocity = int(levels[min(len(levels) - 1, round(a * 50) + 2)])
        result.append(
            Attack(
                float(a),
                float(b),
                int(p),
                Chair(int(k)),
                velocity,
                float(np.clip(local.support[int(i)], 0, 1)),
                float(weight),
                int(i),
            )
        )
    return tuple(sorted([*result, *drums], key=lambda n: (n.start, n.pitch, n.chair)))


def student_calls(base, cache, key):
    blocks = [cache.load(v, key) for v in VIEWS]
    local = infer(blocks, *trained.load(JOINT))
    env = blocks[0]["env"]
    drums = [n for n in base.evidence.joint if n.part == PERC]
    teacher = Calibrator(STUDENT, file_sha256(STUDENT))
    panel = teacher.listen(WAV, local, env, table(drums))
    if not np.array_equal(ordered(panel["single"]), table(base.evidence.joint)):
        raise ValueError("Original attack inventories differ")
    if not np.array_equal(panel["single"][:, :3], panel["replace"][:, :3]):
        raise ValueError("Label control changed the inventory")
    return {k: acoustic(panel[k], local, env, drums) for k in ("pooled", "cut", "replace")}


def attempt(name, reader):
    folder = DEST / name
    folder.mkdir()
    try:
        draft = reader().draft(PRIMARY)
        receipt = edition(draft.score, folder)
        dump(folder / "analysis.json", draft.report)
        result = {"ok": True, "ledger": receipt["digests"]["ledger.json"]}
    except Exception as exc:  # noqa: BLE001 - record each failed transcription independently
        traceback.print_exc()
        result = {"ok": False, "error": str(exc), "type": type(exc).__name__}
    _write_record(folder / "attempt.json", result)


def run(device):
    key = file_sha256(WAV)
    cache = Views()
    base = analyze(WAV, cache, device=device, workers=4)
    attempt("single", lambda: base)
    variants = student_calls(base, cache, key)

    def alternative(name):
        notes = variants["pooled" if name == "shared_clock" else name]
        movement = Movement(base.pulses, replace(base.evidence, joint=notes))
        if name == "shared_clock":
            # Use the same candidate clock list, before re-placing the new events.
            movement.integrated = base.integrated
        return movement

    for name in ARMS[1:]:
        attempt(name, lambda name=name: alternative(name))
    if file_sha256(WAV) != key:
        raise ValueError("Waveform changed while reading")


if __name__ == "__main__":
    run(sys.argv[1])
