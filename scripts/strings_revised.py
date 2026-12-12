"""Publish development reruns only, preserving every first-pass file."""

import json

from edition.notation import Work
from edition.publish import export_data, render_all
from strings.inverse import render
from strings.notation import StringEdition
from strings.transcribe import CREDIT, analyze

from .strings_round import BASE, CACHE, MODES, SPEC, inputs


def main():
    jobs = []
    for item in SPEC["clips"]:
        for mode in MODES:
            label = item["role"]
            roster = ["Cello", "Violin", "Viola", "Violin"] if mode == "roster" else None
            out = BASE / "revised" / label / mode
            score, info, env, spec, notes, assignments = analyze(
                inputs(item), CACHE / "acoustic", roster
            )
            # Identification is added after inference.
            if label == "transfer":
                work = Work(
                    "String Quartet No. 5",
                    "Ludwig van Beethoven    ·    Op. 18 No. 5    ·    III. Andante cantabile",
                    "03",
                    CREDIT,
                )
            else:
                work = Work(
                    "Dissonance Quartet",
                    "Wolfgang Amadeus Mozart    ·    K. 465    ·    I. Adagio",
                    "01" if label == "development" else "02",
                    CREDIT,
                )
            ed = StringEdition(score, info, work)
            if mode == "roster":
                render(spec, notes, assignments, info, out / "Audio")
            export_data(ed, env, out)
            print(
                label,
                mode,
                info["parts"],
                len(info["attacks"]),
                ed.tempo,
                ed.meters,
                len(info["graces"]),
                flush=True,
            )
            jobs.append((ed, out))
    render_all(jobs)
    from .strings_grade import evaluate

    (BASE / "revised.json").write_text(json.dumps(evaluate(BASE / "revised"), indent=2) + "\n")


if __name__ == "__main__":
    main()
