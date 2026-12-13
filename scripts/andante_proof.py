"""Issue paired before and after proofs, including all desks and audible written time."""

import argparse
import json
from pathlib import Path

from experiments.provenance import file_sha256
from symphony.engraving import audit_publication, publish
from symphony.expression import infer_expression
from symphony.score import Score
from symphony.study import MovementInput, build_desk

from .duet_data import dump
from .gatescore_predict import checked, signed
from .study_performance import issue

HOME = Path("outputs/andante-ink")
DESK = Path("outputs/andante-desk")
PINS = Path("benchmarks/andante-spelling-first.json")
CITIES = {"amsterdam": "Amsterdam 1951", "dupage": "DuPage 2004"}
EDITS = {"original": "Base", "both": "Revised"}


def ledger(city, method):
    frozen = json.loads(PINS.read_bytes())[city]["seal"]
    folder = HOME / "first" / city
    return checked(signed(folder, frozen), folder / "predictions" / method / "ledger.json")


def proof(city, method):
    path = ledger(city, method)
    score = Score.load(path)
    out = HOME / "proofs" / city / method
    folder = out / "edition"
    card = out / "audit.json"
    if card.exists():
        raise FileExistsError(card)
    if not (folder / "audit.json").exists():
        publish(
            score,
            folder,
            title="Symphony No. 2",
            subtitle="II. Andante moderato   ·   "
            + CITIES[city]
            + "   ·   "
            + EDITS[method]
            + " study",
            composer="Gustav Mahler",
            workers=3,
            timeout=1400,
            part_musicxml=True,
            expression=infer_expression(score),
        )
    receipt = file_sha256(folder / "audit.json")
    report = audit_publication(score, folder, expected_audit_sha256=receipt)
    print(city, method, report["audits"]["conductor.pdf"], flush=True)
    label = issue(path, "orchestra", out / "readback")
    record = {
        "edition": receipt,
        "score": file_sha256(path),
        "performance": label,
        "pages": report["audits"]["conductor.pdf"]["pages"],
        "warnings": sum(len(r.get("warnings", [])) for r in report["audits"].values()),
    }
    dump(card, record)
    print(record, flush=True)


def desk():
    items = []
    for city, name in CITIES.items():
        timing = None
        for method in ("both", "original"):
            path = ledger(city, method)
            score = Score.load(path)
            if timing is not None and score.clock != timing:
                raise ValueError("The two readings do not share a clock")
            timing = score.clock
            out = HOME / "proofs" / city / method
            meta = json.loads((out / "audit.json").read_bytes())
            audio = out / "readback"
            selected = signed(audio, meta["performance"])
            wav = checked(selected, audio / "ensemble.wav")
            report = json.loads(checked(selected, audio / "report.json").read_bytes())
            if report["score_sha256"] != meta["score"] or meta["score"] != file_sha256(path):
                raise ValueError("Readback provenance mismatch")
            printed = out / "edition"
            audit_publication(score, printed, expected_audit_sha256=meta["edition"])
            pin = meta["edition"]
            alternate = out / "reflow"
            if alternate.exists():
                repaginated = audit_publication(score, alternate)
                updated = repaginated["audits"]["conductor.pdf"]
                if updated.get("original_audit") != pin or updated["warnings"]:
                    raise ValueError("Reflow has no verified source or still has layout warnings")
                printed = alternate
                pin = file_sha256(printed / "audit.json")
            items.append(
                MovementInput(
                    city + "-" + method,
                    path,
                    printed / "conductor.pdf",
                    wav,
                    title=name + " · " + EDITS[method],
                    symbol="II",
                    edition_audit=printed / "audit.json",
                    edition_audit_sha256=pin,
                    readback_origin=0.0,
                )
            )
    build_desk(items, DESK, title="Mahler II · Andante · Two clocks, two revisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proof", nargs=2, metavar=("CITY", "READING"))
    a = p.parse_args()
    if a.proof:
        if a.proof[0] not in CITIES or a.proof[1] not in EDITS:
            p.error("Expected amsterdam or dupage and both or original")
        proof(*a.proof)
    else:
        desk()
