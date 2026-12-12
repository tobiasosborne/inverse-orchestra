"""Cross note-boundary changes with both pulse readers on the open KRAISLER panel."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.duet.score import arrange as prior
from experiments.metre.score import arrange
from experiments.quartet.export import validator

from .duet_data import CACHE, DEV, GRADING, dump, rows, sha
from .duet_draft import export
from .duet_grade import SYMBOLIC, average
from .duet_publish import performance, print_score
from .duet_round import folder
from .duet_written import written
from .metre_study import inputs
from .reattack_round import OUT as ATTACK
from .reattack_round import verify

OUT = Path("outputs/duet/cross")
TRIALS = {
    "original": (prior, "fusion"),
    "ends": (prior, "events"),
    "metre": (arrange, "fusion"),
    "combined": (arrange, "events"),
    "added": (arrange, "reattack"),
}


def infer(job):
    role, r = job
    key = r["sha256"]
    with np.load(CACHE / (key + ".npz")) as f:
        evidence = {k: f[k] for k in ("beat", "base", "env")}
    files = {}
    with np.load(ATTACK / role / (key + ".npz")) as z:
        for name, (reader, arm) in TRIALS.items():
            events = z[arm]
            draft = reader(evidence, events)
            dest = OUT / role / r["id"] / r["room"] / name
            file = export(draft, dest, kraisler=True)
            if name == "original" and sha(file) != sha(folder(role) / "notation" / key / file.name):
                raise ValueError("Baseline failed to reproduce")
            files[name] = {"musicxml": sha(file), "playback": sha(dest / "playback.mid")}
            if name in ("metre", "combined"):
                performance(z["events"], evidence["env"], dest / "performance.mid")
                title = f"Duet {r['id']}   ·   {r['room'].capitalize()}"
                audit = print_score(draft, dest, title)
                audit.update(audio=key, notation=sha(file), performance=len(events))
                dump(dest / "audit.json", audit)
                files[name].update(pages=audit["pages"], warnings=audit["warnings"])
    return files


def summarize(role, records):
    ref = DEV if role == "dev" else GRADING
    entries = []
    for r in rows(role):
        scores = {}
        for name in TRIALS:
            file = OUT / role / r["id"] / r["room"] / name / "score.musicxml"
            if records[r["sha256"]][name]["musicxml"] != sha(file):
                raise ValueError("Changed music")
            scores[name] = written(ref / (r["id"] + ".musicxml"), file)
        entries.append({**r, "scores": scores})
    overall = {}
    for name in TRIALS:
        values = {
            m: average([{"id": e["id"], "value": e["scores"][name][m]["f1"]} for e in entries])
            for m in SYMBOLIC
        }
        values.update({m: sum(e["scores"][name][m] for e in entries) for m in ("meter", "grid")})
        overall[name] = values
        print(role, name, *(round(values[k]["mean"] * 100, 3) for k in SYMBOLIC), values["grid"])
    return {"entries": entries, "overall": overall}


def main():
    sources = {}
    roles = ("dev", "test")
    for role in roles:
        verify(role)
        sources[role] = {**inputs(role), "boundaries": sha(ATTACK / role / "seal.json")}
    validator()
    items = [(role, r) for role in roles for r in rows(role)]
    with ProcessPoolExecutor(6) as pool:
        results = {r["sha256"]: f for (_, r), f in zip(items, pool.map(infer, items), strict=True)}
    dump(OUT / "exports.json", results)
    report = {
        "status": "post-opening development",
        "sources": sources,
        "exports": sha(OUT / "exports.json"),
        "code": {
            str(p): sha(p)
            for p in [
                Path("scripts/duet_cross.py"),
                Path("scripts/duet_draft.py"),
                Path("scripts/duet_publish.py"),
                *Path("experiments/metre").glob("*.py"),
            ]
        },
    }
    for role in roles:
        report[role] = summarize(role, results)
    dump(OUT / "results.json", report)
    for k in ("pages", "warnings"):
        print(
            k,
            sum(
                r[name][k] if k == "pages" else len(r[name][k])
                for r in results.values()
                for name in ("metre", "combined")
            ),
        )


if __name__ == "__main__":
    main()
