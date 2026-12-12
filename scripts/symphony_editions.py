"""Publish five DuPage research editions after verifying the original predictions."""

import argparse
import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter

from symphony.engraving import audit_publication, publish
from symphony.score import Score

from .duet_data import dump, sha
from .symphony_round import verify

ROOT = Path("outputs/symphony")
PANEL = Path("benchmarks/symphony-editions.json")
DEST = ROOT / "first-edition"
TITLES = (
    "I. Allegro maestoso",
    "II. Andante moderato",
    "III. In ruhig fließender Bewegung",
    "IV. Urlicht",
    "V. Im Tempo des Scherzos",
)


def ledgers(manifest=PANEL):
    info = json.loads(manifest.read_text())
    if info["version"] != 1 or [r["movement"] for r in info["series"]] != [1, 2, 3, 4, 5]:
        raise ValueError("Expected five ordered movement records")
    verified = {}
    result = []
    for r in info["series"]:
        directory = ROOT / r["directory"]
        if directory not in verified:
            verified[directory] = (r["seal"], verify(directory, r["seal"], archived=True))
        signature, inputs = verified[directory]
        if signature != r["seal"] or r["audio"] not in inputs:
            raise ValueError("Score and recording identity disagree")
        key = r["audio"]
        f = directory / "predictions" / key / info["candidate"] / "ledger.json"
        if sha(f) != r["ledger"]:
            raise ValueError("Changed source ledger")
        score = Score.load(f)
        if (len(score.notes), len(score.chairs)) != (r["attacks"], r["chairs"]):
            raise ValueError("Unexpected event or desk count")
        result.append(f)
    return result


def movement(ledger, index, root, workers=4):
    dest = root / str(index)
    score = Score.load(ledger)
    if not (dest / "audit.json").exists():
        publish(
            score,
            dest,
            title="Symphony No. 2",
            subtitle=TITLES[index - 1]
            + "   ·   DuPage Symphony Orchestra   ·   Automatic study draft",
            composer="Gustav Mahler",
            workers=workers,
            part_musicxml=True,
            timeout=1200,
        )
    audit = audit_publication(score, dest)
    return {
        "ledger": sha(ledger),
        "manifest": sha(dest / "audit.json"),
        "conductor": sha(dest / "conductor.pdf"),
        "pages": audit["audits"]["conductor.pdf"]["pages"],
        "desks": len(score.chairs),
        "attacks": len(score.notes),
        "player_pages": sum(audit["audits"][f"parts/{c.code}.pdf"]["pages"] for c in score.chairs),
        "warnings": sum(len(r.get("warnings", [])) for r in audit["audits"].values()),
    }


def book(root, reports):
    """Make movement bookmarks, leaving all single-movement files unmodified."""
    dest = root / "mahler-ii.pdf"
    file = PdfWriter()
    for i, rec in enumerate(reports, 1):
        part = root / str(i) / "conductor.pdf"
        if sha(part) != rec["conductor"]:
            raise ValueError("Modified score")
        file.append(part, outline_item=TITLES[i - 1])
    file.add_metadata(
        {
            "/Title": "Gustav Mahler · Symphony No. 2 · Automatic study draft",
            "/Subject": "From the DuPage Symphony Orchestra performance, Barbara Schubert, 22 May 2004. Recording by Eric Pancer. Review required.",
        }
    )
    with dest.open("xb") as f:
        file.write(f)
    file.close()
    with dest.open("rb") as f:
        result = PdfReader(f, strict=True)
        if len(result.pages) != sum(r["pages"] for r in reports) or len(result.outline) != 5:
            raise ValueError("Inconsistent combined book")
    return sha(dest)


def main(root, workers):
    if (root / "mahler-ii.pdf").exists() or (root / "edition.json").exists():
        raise FileExistsError("Preserve the published volume")
    sources = ledgers()
    reports = []
    for i, path in enumerate(sources, 1):
        record = movement(path, i, root, workers)
        reports.append(record)
        print(i, record, flush=True)
    if sources != ledgers():
        raise ValueError("Input changed")
    result = {"sources": sha(PANEL), "movements": reports, "book": book(root, reports)}
    dump(root / "edition.json", result)
    print("Combined score", result["book"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = p.parse_args()
    main(args.out, args.workers)
