"""Engrave and audit the selected states. No re-quantization occurs here."""

import json

import numpy as np
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link

from orchestra.engrave import render
from orchestra.export import audit, midi, xml
from orchestra.grade import rendered
from orchestra.parts import PARTS
from scripts.book import cover
from scripts.mahler import CREDIT, SUBTITLES, TITLE

from .engine import read_score
from .observations import OUT

ROOT = OUT / "mahler"


def engrave(folder, title, subtitle, credit, workers=6):
    score = read_score(folder)
    log = json.loads((folder / "search.json").read_text())
    actual = rendered(score)
    expected = np.load(folder / "predictions.npz")["final"]
    # Accommodate corrected signatures for time-equivalent readings.
    if not np.allclose(expected, actual, atol=1.0e-7):
        raise ValueError("Score changed after search")
    count = sum(1 for _ in score.rows())
    assert count == log["written_notes"]
    audit(score, folder / "notes.csv")
    xml(score, folder / "score.musicxml", title, subtitle, credit)
    midi(score, folder / "score.mid")
    pages = render(score, folder, title, subtitle, credit, workers)
    stats = {
        "title": title,
        "subtitle": subtitle,
        "seconds": log["seconds"],
        "pages": pages,
        "bars": log["bars"],
        "written_notes": count,
        "pulse_unit": score.grid.unit,
        "key": score.key,
        "mode": score.mode,
        "staff_notes": {
            PARTS[k].name: sum(len(c.notes) for c in ch) for k, ch in score.parts.items()
        },
    }
    (folder / "summary.json").write_text(json.dumps(stats, indent=2))
    print(folder, pages, log["bars"], count, flush=True)


def book(root=ROOT):
    ms = [json.loads((root / str(i) / "summary.json").read_text()) for i in range(1, 6)]
    front, links = cover(ms)
    pdf = PdfWriter()
    pdf.append(front, outline_item="Contents")
    for i, m in enumerate(ms, 1):
        pdf.append(root / str(i) / "score.pdf", outline_item=m["subtitle"])
    for page, rect in links:
        pdf.add_annotation(0, Link(rect=rect, target_page_index=page))
    pdf.add_metadata(
        {
            "/Title": "Mahler II • Score inference from audio",
            "/Subject": "Joint score and performance search • experimental edition",
        }
    )
    path = root / "Mahler-II-score-search.pdf"
    pdf.write(path)
    print(path, len(pdf.pages), "pages", flush=True)
    assert all(len(p.get_contents().get_data()) > 100 for p in PdfReader(path).pages)


if __name__ == "__main__":
    import sys

    for i in sys.argv[1:] or list("43125"):
        engrave(ROOT / i, TITLE, SUBTITLES[int(i) - 1], CREDIT)
    if all((ROOT / i / "summary.json").exists() for i in "12345"):
        book()
