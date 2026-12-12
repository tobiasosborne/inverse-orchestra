"""Optional sensitivity analysis for negative onsets in the dry synth only."""

import json
from copy import copy
from pathlib import Path
from unittest.mock import patch

from experiments import adaptation
from strings.adaptation import reconstruction

from .adaptation_round import (
    CACHE,
    ROOT,
    SOURCE,
    check_audio,
    digest,
    dump,
    items,
    listener,
    validate_calibration,
    verify_predictions,
)

EXTRA = ROOT / "boundary"


def bounded(spec, notes, *args):
    adjusted = [copy(n) for n in notes]
    for n in adjusted:
        n.a = max(0.0, n.a)
    return reconstruction(spec, adjusted, *args)


def recover():
    verify_predictions()
    if EXTRA.exists() or (SOURCE / "grading").exists():
        raise FileExistsError("Recovery must be saved before opening labels")
    states = validate_calibration()
    for i, record in enumerate(items()):
        original = ROOT / "predictions" / str(i)
        if (
            json.loads((original / "run.json").read_text()).get("failure")
            != "Invalid onset or duration"
        ):
            continue
        dest = EXTRA / str(i)
        with patch.object(adaptation, "reconstruction", bounded):
            result = adaptation.predict(
                check_audio(record["test"]),
                CACHE,
                listener,
                states[i],
                states[record["other"]],
                dest,
            )
        dump(dest / "run.json", result)
        for f in original.glob("*/*"):
            if digest(f) != digest(dest / f.relative_to(original)):
                raise ValueError(f"Recovery changed an existing prediction {f}")
    files = {str(f.relative_to(EXTRA)): digest(f) for f in EXTRA.rglob("*") if f.is_file()}
    dump(
        EXTRA / "sealed.json",
        {
            "files": files,
            "script": digest(Path(__file__)),
            "original": digest(ROOT / "sealed.json"),
        },
    )
    print("Recovery SHA-256", digest(EXTRA / "sealed.json"))


if __name__ == "__main__":
    recover()
