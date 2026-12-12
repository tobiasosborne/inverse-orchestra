"""Post-test tuning and pulse warnings. Never rewrite a sealed score."""

import argparse
import json
from dataclasses import replace

import numpy as np

from experiments.quartet.export import export

from .quartet_data import FEATURES, GRADING, OUT, TRAINING, audio, dump, items
from .quartet_round import PRIMARY, STUDY, verify
from .quartet_score import decode

REVIEW = OUT.parent / "review"


def tuning(cents, fifths):
    """Compare two pitch spellings of the same sounding frequency.

    For ambiguous tuning prefer a nearby concert A and simpler key signature.
    The two costs are priors and have no probability interpretation.
    """

    def cost(delta, key):
        return 0.5 * ((delta - 8) / 25) ** 2 + 0.55 * abs(key)

    shift = 1 if cents > 0 else -1
    alternative = (fifths + 7 * shift + 6) % 12 - 6
    benefit = cost(cents, fifths) - cost(cents - shift * 100, alternative)
    return shift if abs(cents) >= 32 and benefit > 0.6 else 0


def scale_warning(paths):
    """Flag close competing readings of the same attacks at another pulse level."""

    def quarters(path):
        n, d = path["meter"]
        return path["bars"] * 4 * n / d

    first = paths[0]
    for trial in paths[1:]:
        ratio = quarters(trial) / quarters(first)
        if first["score"] - trial["score"] > 3:
            break
        if abs(abs(np.log2(ratio)) - 1) < 0.09:
            return float(ratio)
    return None


def collect(dev):
    root = STUDY if dev else OUT
    verify(dev)
    role = "dev" if dev else "test"
    rows = []
    for r in items(role):
        key = r["sha256"]
        first = json.loads((root / "predictions" / key / PRIMARY / "run.json").read_text())
        with np.load(FEATURES / (key + ".npz")) as f:
            cents = float(f["tuning"][0])
        shift = tuning(cents, first["key"])
        rows.append(
            {
                "id": r["id"],
                "sha256": key,
                "cents": cents,
                "key": first["key"],
                "shift": shift,
                "rival_ratio": scale_warning(first["paths"]),
            }
        )
        if shift:
            # Shift all pitched events and re-spell. Keep timing and staff unchanged.
            ed, ledger, _ = decode(audio(r))
            ed.score.key = (first["key"] + 7 * shift + 6) % 12 - 6
            for line in ed.score.parts.values():
                for chord in line:
                    chord.notes = tuple(replace(n, pitch=n.pitch + shift) for n in chord.notes)
            for event in ledger:
                event[3] += shift
            export(ed, ledger, REVIEW / role / (r["id"] + ".musicxml"))
    dump(REVIEW / (role + ".json"), rows)
    return rows


def diagnose(dev, rows):
    from .quartet_grade import marks
    from .quartet_reference import read
    from .strings_grade import xml

    root = STUDY if dev else OUT
    role = "dev" if dev else "test"
    dest = REVIEW / role
    scores = []
    for r in rows:
        rec = root / "predictions" / r["sha256"] / PRIMARY
        ref = read((TRAINING if dev else GRADING) / (r["id"] + ".krn"))
        before = marks(ref, xml(rec / "score.musicxml"))["written_part"]["f1"]
        after = (
            marks(ref, xml(dest / (r["id"] + ".musicxml")))["written_part"]["f1"]
            if r["shift"]
            else before
        )
        # The scale diagnosis below is a score-informed comparison only.
        events = next(iter(ref.values()))
        length = float(sum(v[2] for v in events["bars"]))
        first = json.loads((rec / "run.json").read_text())
        ratio = first["bars"][-1] / 12 / length
        scores.append(
            {
                **r,
                "before": before,
                "after": after,
                "factor_two": bool(abs(abs(np.log2(ratio)) - 1) < 0.09),
            }
        )
    flagged = [s for s in scores if s["shift"]]
    uncertain = [s for s in scores if s["rival_ratio"] is not None]
    print(
        role,
        len(scores),
        "tuning",
        len(flagged),
        [(v["id"], round(v["before"], 3), round(v["after"], 3)) for v in flagged],
    )
    print(
        "scale",
        len(uncertain),
        "flags",
        sum(v["factor_two"] for v in uncertain),
        "correct of",
        sum(v["factor_two"] for v in scores),
    )
    dump(REVIEW / (role + "-diagnostic.json"), scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    diagnose(args.dev, collect(args.dev))
