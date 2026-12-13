"""Assemble the five first Amsterdam readings, preserving explicit vocal assumptions."""

import argparse
import json
from pathlib import Path

import numpy as np
from pypdf import PdfReader, PdfWriter

from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.chorus import replace_chorus
from symphony.engraving import audit_publication, publish
from symphony.expression import infer_expression
from symphony.score import Score
from symphony.study import MovementInput, build_desk
from symphony.transcribe import edition

from .duet_data import dump
from .gatescore_predict import checked, signed
from .symphony_editions import TITLES

ROOT = Path("outputs/festival")
PANEL = Path("benchmarks/festival-receipts.json")
SUBJECT = "Concertgebouw Orchestra, Otto Klemperer, Amsterdam 1951. Automatic study draft. Vocal assumptions in IV and V. Review required."
SUBTITLES = (
    "orchestral draft",
    "orchestral draft",
    "orchestral draft",
    "with one estimated solo voice",
    "with four estimated choral lines",
)


def inputs(index):
    if index == 2:
        base = Path("outputs/concert/andante")
        digest = "db555d32a43f0bff3cf52a882af011c82f8a3c89b71525622698adbb1adb9b0c"
    elif index == 4:
        base = Path("outputs/aria/concert")
        digest = "e9d8b1576ae74805345cab77fab4c3d2952c7a7a09e1d5befb4805c44c1d7263"
    else:
        row = json.loads(PANEL.read_bytes())[str(index)]
        if index == 5:
            base = ROOT / "recovery" / "5"
            digest = row["recovery_seal"]
        else:
            base = ROOT / "first" / str(index)
            digest = row["read"]
    files = signed(base, digest)
    ledger = base / (
        "reading/combined/ledger.json" if index == 4 else "predictions/integrated/ledger.json"
    )
    checked(files, ledger)
    extra = []
    if index == 5:
        for name in ("evidence.npz", "attempt.json"):
            extra.append(checked(files, base / "chorus" / name))
    return digest, base, ledger, extra


def arrange(index, out):
    digest, base, path, extra = inputs(index)
    score = Score.load(path)
    files = [
        path,
        *extra,
        base / "seal.json",
        base / "freeze.json",
        Path(__file__),
        "scripts/duet_data.py",
        "scripts/gatescore_predict.py",
        "scripts/symphony_editions.py",
        "symphony/score.py",
        "symphony/solo.py",
        "symphony/chorus.py",
        "symphony/placement.py",
        "symphony/transcribe.py",
        *Path("symphony/engraving").glob("*.py"),
    ]
    full = out / "full"
    outputs = [full / "ledger.json", out / "selection.json"]
    folders = [full]
    if extra:
        outputs.append(out / "voices" / "ledger.json")
        folders.append(out / "voices")
    run = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        outputs=outputs,
        output_dirs=folders,
        settings={"movement": index, "source": digest, "selection": SUBTITLES[index - 1]},
    )
    membership = {
        "source": digest,
        "original": file_sha256(path),
        "selection": SUBTITLES[index - 1],
    }
    if extra:
        if json.loads(extra[1].read_bytes())["evidence"] != file_sha256(extra[0]):
            raise ValueError("Changed chorus evidence")
        with np.load(extra[0], allow_pickle=False) as data:
            chorus, score, record = replace_chorus(score, data["events"])
        membership["voices"] = edition(chorus, out / "voices")
        membership["placements"] = record
    membership["edition"] = edition(score, full)
    if not extra and membership["edition"]["digests"]["ledger.json"] != file_sha256(path):
        raise ValueError("Reassembly changed a sealed source")
    dump(out / "selection.json", membership)
    seal = run.seal()
    verify_run(Path.cwd(), out, seal)
    print("Selected", index, len(score.notes), len(score.bars), len(score.chairs), seal, flush=True)
    return seal


def typeset(ledger, index, root, workers):
    out = root / str(index)
    score = Score.load(ledger)
    expression = infer_expression(score)
    if not (out / "audit.json").exists():
        publish(
            score,
            out,
            title="Symphony No. 2",
            subtitle=TITLES[index - 1] + "   ·   Amsterdam 1951   ·   " + SUBTITLES[index - 1],
            composer="Gustav Mahler",
            workers=workers,
            timeout=1400,
            part_musicxml=True,
            expression=expression,
        )
    report = audit_publication(score, out)
    result = {
        "ledger": file_sha256(ledger),
        "manifest": file_sha256(out / "audit.json"),
        "conductor": file_sha256(out / "conductor.pdf"),
        "pages": report["audits"]["conductor.pdf"]["pages"],
        "desks": len(score.chairs),
        "attacks": len(score.notes),
        "bars": len(score.bars),
        "player_pages": sum(report["audits"][f"parts/{c.code}.pdf"]["pages"] for c in score.chairs),
        "warnings": sum(len(r.get("warnings", [])) for r in report["audits"].values()),
        "dynamics": len(expression.dynamics),
        "hairpins": len(expression.hairpins),
    }
    print(index, result, flush=True)
    return result


def selection(index, root=ROOT):
    source = root / "selection" / str(index)
    receipt = root / "receipts" / f"{index}.json"
    expected = json.loads(receipt.read_bytes())["selection"]
    folder = source / "full"
    entries = signed(source, expected)
    return checked(entries, folder / "ledger.json")


def volume(root, workers):
    destination = root / "edition"
    book = destination / "mahler-ii.pdf"
    if book.exists():
        raise FileExistsError(book)
    reports = []
    owner = PdfWriter()
    for i in range(1, 6):
        result = typeset(selection(i, root), i, destination, workers)
        reports.append(result)
        owner.append(destination / str(i) / "conductor.pdf", outline_item=TITLES[i - 1])
    owner.add_metadata(
        {
            "/Title": "Symphony No. 2 · Amsterdam, 1951 · Automatic study draft",
            "/Author": "Gustav Mahler",
            "/Subject": SUBJECT,
        }
    )
    with book.open("xb") as f:
        owner.write(f)
    owner.close()
    with book.open("rb") as f:
        checked_pdf = PdfReader(f, strict=True)
        if (
            len(checked_pdf.pages) != sum(r["pages"] for r in reports)
            or len(checked_pdf.outline) != 5
        ):
            raise ValueError("Incomplete concert volume")
    dump(
        destination / "edition.json",
        {"movements": reports, "book": file_sha256(book), "credits": SUBJECT},
    )


def desk(root):
    profiles = []
    records = json.loads((root / "edition/edition.json").read_bytes())["movements"]
    for i, rec in enumerate(records, 1):
        printed = root / "edition" / str(i)
        sound = root / "readback" / str(i)
        report = json.loads((sound / "report.json").read_bytes())
        if rec["ledger"] != report["score_sha256"] or report["sha256"] != file_sha256(
            sound / "ensemble.wav"
        ):
            raise ValueError("Readback and score differ")
        number, title = TITLES[i - 1].split(". ", 1)
        profiles.append(
            MovementInput(
                str(i),
                selection(i, root),
                printed / "conductor.pdf",
                sound / "ensemble.wav",
                title=title,
                symbol=number,
                edition_audit=printed / "audit.json",
                edition_audit_sha256=rec["manifest"],
                readback_origin=0.0,
            )
        )
    if len(profiles) != 5:
        raise ValueError("Missing movements")
    build_desk(profiles, root / "desk", title="Mahler II · Amsterdam 1951 · Study draft")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("part", "book", "desk"))
    p.add_argument("index", type=int, choices=range(1, 6), nargs="?")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    a = p.parse_args()
    if a.step == "part":
        if not a.index:
            p.error("Supply a movement number")
        card = ROOT / "receipts" / f"{a.index}.json"
        card.parent.mkdir(parents=True, exist_ok=True)
        if not card.exists():
            digest = arrange(a.index, ROOT / "selection" / str(a.index))
            dump(card, {"selection": digest})
        typeset(selection(a.index), a.index, ROOT / "edition", a.workers)
    elif a.step == "book":
        volume(ROOT, a.workers)
    else:
        desk(ROOT)
