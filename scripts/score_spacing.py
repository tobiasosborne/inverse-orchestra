"""Re-engrave a crowded conductor score, preserving every note and all the player files."""

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfReader

from experiments.provenance import file_sha256
from symphony.engraving import audit_publication
from symphony.engraving.lily import engrave_file, source, write_source
from symphony.engraving.rhythm import Layout
from symphony.expression import ExpressionPlan
from symphony.score import Score


def alternatives(text):
    """Offer a little more height on the same paper before reducing staff size."""
    paper, marker, music = text.partition(r"\header {")
    if not marker or not re.search(r"set-default-paper-size \"a3\"", paper):
        raise ValueError("Expected an A3 conductor source")
    tighter = paper.replace(r"top-margin = 16\mm", r"top-margin = 14\mm").replace(
        r"bottom-margin = 17\mm", r"bottom-margin = 15\mm"
    )
    if tighter != paper:
        yield "margins", tighter + marker + music
    for factor in (0.98, 0.96, 0.93, 0.90):

        def reduce_size(m, ratio=factor):
            current = float(m[1])
            return "set-global-staff-size " + format(max(10.5, ratio * current), ".2f")

        scaled = re.sub(r"set-global-staff-size ([0-9.]+)", reduce_size, tighter, count=1)
        if scaled != tighter:
            yield f"staff-{factor:.2f}", scaled + marker + music


def reflow(ledger, original, digest, out):
    if out.exists() or out.resolve().is_relative_to(original.resolve()):
        raise FileExistsError("Use an independent, empty destination")
    score = Score.load(ledger)
    audit = audit_publication(score, original, expected_audit_sha256=digest)
    previous = audit["audits"]["conductor.pdf"]
    if not any("over-full page" in w for w in previous["warnings"]):
        raise ValueError("No vertical compression warning")
    plan = original / "expression.json"
    annotated = ExpressionPlan.load(plan) if plan.exists() else None
    # Compile a regenerated source made from the ledger. Never execute a
    # LilyPond program supplied in an external publication.
    generated = source(Layout(score), expression=annotated, **audit["presentation"])
    if generated != (original / "sources/conductor.ly").read_text():
        raise ValueError("Unable to recreate the original conductor source")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "clean"
        shutil.copytree(original, stage)
        lily = stage / "sources/conductor.ly"
        for policy, variant in alternatives(generated):
            write_source(lily, variant)
            pdf, warnings = engrave_file(lily, timeout=1400)
            if warnings:
                continue
            with pdf.open("rb") as f:
                pages = len(PdfReader(f, strict=True).pages)
            pdf.replace(stage / "conductor.pdf")
            audit["audits"]["conductor.pdf"] = {
                "pages": pages,
                "warnings": [],
                "layout": policy,
                "original_audit": digest,
                "original_warnings": previous["warnings"],
            }
            for name in ("sources/conductor.ly", "sources/conductor.log", "conductor.pdf"):
                audit["files_sha256"][name] = file_sha256(stage / name)
            record = stage / "audit.json"
            record.write_text(json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n")
            checksum = file_sha256(record)
            audit_publication(score, stage, expected_audit_sha256=checksum)
            if file_sha256(original / "audit.json") != digest:
                raise ValueError("Original changed during typesetting")
            stage.rename(out)
            return {"policy": policy, "pages": pages, "audit": checksum}
    raise ValueError("No warning-free reflow, retain original")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("digest")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(reflow(a.ledger, a.original, a.digest, a.out))
