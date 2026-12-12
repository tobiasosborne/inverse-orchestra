"""Measure transcription downstream of synthesis on one known, original composition."""

import json
from pathlib import Path

import numpy as np

from experiments.phrase.performance import ARMS

from .duet_data import dump, sha
from .duet_draft import transcribe
from .duet_metrics import evaluate
from .duet_written import written
from .phrase_data import OUT
from .phrase_play import DEST

HERE = OUT / "roundtrip"
SCORE = Path("outputs/duet/night-ferry")
MODES = ("native", "fusion")


def seal():
    predictions = {}
    for mode in MODES:
        predictions[mode] = {}
        for player in ARMS:
            dest = HERE / mode / player
            wave = DEST / (player + ".wav")
            if not dest.exists():
                transcribe(wave, dest, mode)
            file = dest / "audit.json"
            meta = json.loads(file.read_text())
            if meta["detector"] != mode or meta["input"] != sha(wave):
                raise ValueError("Wrong detector or audio")
            for name, digest in meta["files"].items():
                if sha(dest / name) != digest:
                    raise ValueError("Changed outputs")
            predictions[mode][player] = sha(file)
    freeze = HERE / "predictions.json"
    if freeze.exists():
        if json.loads(freeze.read_text()) != predictions:
            raise ValueError("Changed first estimates")
    else:
        dump(freeze, predictions)
    return sha(freeze)


def grade():
    locked = seal()
    control = json.loads((DEST / "report.json").read_text())
    reference = SCORE / "night-ferry.json"
    notes = json.loads(reference.read_text())
    if notes["midi"] != control["midi"] or notes["midi"] != sha(SCORE / "night-ferry.mid"):
        raise ValueError("Different composition")
    events = notes["events"]
    violin = [[n["pitch"], n["start"], n["hold"]] for n in events if n["part"] == 0]
    np.testing.assert_array_equal(violin, control["melody"])
    truth = np.array(
        sorted(
            [n["start"], n["start"] + n["hold"], n["pitch"], int(n["part"] == 0)] for n in events
        )
    )
    table = {}
    for mode in MODES:
        table[mode] = {}
        for player in ARMS:
            root = HERE / mode / player
            score = written(SCORE / "score.musicxml", root / "score.musicxml")
            with np.load(root / "events.npz") as f:
                attacks = evaluate(truth, f["performance"])
            table[mode][player] = {"scheduled": attacks, "written": score}
            print(
                mode,
                player,
                score["reference_meter"],
                score["predicted_meter"],
                score["bars"],
                *(
                    round(s[k]["f1"] * 100, 2)
                    for s, k in [
                        (attacks, "player"),
                        (attacks, "violin"),
                        (score, "onset"),
                        (score, "written"),
                        (score, "spelling"),
                    ]
                ),
            )
    result = {
        "seal": locked,
        "scheduled": sha(reference),
        "score": sha(SCORE / "score.musicxml"),
        "table": table,
    }
    dest = HERE / "results.json"
    if dest.exists() and json.loads(dest.read_text()) != json.loads(
        json.dumps(result, default=lambda v: v.item())
    ):
        raise ValueError("Different grades")
    if not dest.exists():
        dump(dest, result)
    print("Round trip", locked, sha(dest))


if __name__ == "__main__":
    grade()
