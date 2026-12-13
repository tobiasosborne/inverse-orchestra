"""One anonymous waveform. Issue a first score and fixed alternatives on the same attacks."""

import argparse
import time
import traceback
from pathlib import Path

from experiments.phase_grid import revise
from experiments.provenance import file_sha256
from experiments.sections.views import Views
from experiments.values import revise as durations
from symphony.movement import PRIMARY
from symphony.transcribe import edition

from .movement_read import analyze, dump, write_audit

AUDIO = Path("inbox/performance.wav")
OUTPUT = Path("predictions")
CACHE = Path("runs/sections/acoustic")
ARMS = (PRIMARY, "phase", "lengths", "shorter", "shorter-phase", "longer")


def issue(movement, root, key):
    drafts = {}
    for name in ARMS:
        path = root / name
        path.mkdir()
        try:
            base = (
                "shorter"
                if name.startswith("shorter")
                else "longer"
                if name == "longer"
                else PRIMARY
            )
            if base not in drafts:
                drafts[base] = movement.draft(base)
            draft = drafts[base]
            score = draft.score
            analysis = dict(draft.report)
            if name in ("phase", "shorter-phase"):
                score, analysis["phase"] = revise(score)
            if name == "lengths":
                score = durations(score, move=False)
            if (
                score.attacks != draft.score.attacks
                or score.bars != draft.score.bars
                or score.clock != draft.score.clock
            ):
                raise ValueError("Revision changed a performance or grid")
            if {n.attack for n in score.notes} != {n.attack for n in draft.score.notes}:
                raise ValueError("Written attack inventory changed")
            score.validate_evidence(draft.report["placement"]["tolerance_seconds"])
            analysis["choice"] = name
            dump(path / "analysis.json", analysis)
            result = edition(score, path)
            print(name, result["written"], result["bars"], flush=True)
        except Exception as exc:  # noqa: BLE001 - record each failed reading independently
            traceback.print_exc()
            result = {"failure": repr(exc)}
        dump(path / "attempt.json", result | {"method": name, "audio": key})


def run(key, device, workers):
    import torch

    if file_sha256(AUDIO) != key or any(OUTPUT.iterdir()) or any(CACHE.iterdir()):
        raise ValueError("Require one sealed anonymous input, a fresh output and empty caches")
    start = time.monotonic()
    movement = analyze(AUDIO, Views(), device=device, workers=workers)
    write_audit(movement.evidence.audit, OUTPUT / "evidence.json.gz")
    issue(movement, OUTPUT, key)
    if file_sha256(AUDIO) != key:
        raise ValueError("Waveform changed during the reading")
    dump(
        OUTPUT / "runtime.json",
        {
            **movement.evidence.audit["runtime"],
            "total_seconds": time.monotonic() - start,
            "max_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else 0,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key")
    p.add_argument("device", choices=("cuda", "cpu"))
    p.add_argument("workers", type=int, choices=range(1, 7))
    args = p.parse_args()
    run(args.key, args.device, args.workers)
