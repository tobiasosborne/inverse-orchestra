"""Diagnostic upper bounds with a frozen set of notated events. No predictions exported."""

import json
from pathlib import Path

import numpy as np

from orchestra.corpus import material
from orchestra.evidence import events
from orchestra.grade import counts, describe_reference, rendered, summarize
from orchestra.notation import arrange
from orchestra.pulse import make_grid

OUT = Path("outputs/research")
CACHE = Path("runs/explore")


def baseline():
    weights = dict(np.load("weights/sections.npz"))
    by_file = {}
    for path in material("test"):
        d = dict(np.load(path))
        e = events(d, weights)
        ref = describe_reference(path)
        score = arrange(e, make_grid(d["beat"], e), d["env"])
        est = rendered(score)

        def match(section, cols, ref=ref, est=est):
            a, b = ref.copy(), est.copy()
            for col in (4, 5, 6):
                if col not in cols:
                    a[:, col] = b[:, col] = 0
            return counts(a, b, section=section, written=True).tolist()

        by_file[path.stem] = {
            key: match(section, cols)
            for key, section, cols in [
                ("pitch_time", False, []),
                ("section", True, []),
                ("section_meter", True, [5]),
                ("section_meter_position", True, [4, 5]),
                ("section_position_length", True, [4, 6]),
                ("written", True, [4, 5, 6]),
                ("written_oracle_section", False, [4, 5, 6]),
                ("written_oracle_section_meter", False, [4, 6]),
            ]
        }
    total = {
        k: summarize(np.sum([x[k] for x in by_file.values()], axis=0))
        for k in next(iter(by_file.values()))
    }
    print(json.dumps(total, indent=2))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "bounds.json").write_text(
        json.dumps({"pooled": total, "per_recording": by_file}, indent=2)
    )


if __name__ == "__main__":
    baseline()
