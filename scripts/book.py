"""Combine the five movement PDFs with a contents page and navigation."""

import json
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
from reportlab.lib.pagesizes import A3
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

OUT = Path("outputs")


def cover(movements):
    serif, sans, italic = "Times-Roman", "Helvetica", "Times-Italic"
    folder = Path("/usr/share/fonts/truetype")
    fonts = [
        "ebgaramond/EBGaramond12-Regular.ttf",
        "lato/Lato-Regular.ttf",
        "ebgaramond/EBGaramond12-Italic.ttf",
    ]
    if all((folder / f).is_file() for f in fonts):
        for i, f in enumerate(fonts):
            pdfmetrics.registerFont(TTFont(f"face{i}", str(folder / f)))
        serif, sans, italic = "face0", "face1", "face2"
    buf = BytesIO()
    c = Canvas(buf, pagesize=A3)
    w, h = A3
    accent = "#125867"
    ink = "#172435"
    left, right = 80, w - 80

    def line(y):
        c.setStrokeColorRGB(0.68, 0.75, 0.75)
        c.setLineWidth(0.65)
        c.line(left, h - y, right, h - y)

    def write(x, y, s, font=sans, pt=15, col=ink, align=False):
        c.setFillColor(col)
        c.setFont(font, pt)
        (c.drawRightString if align else c.drawString)(x, h - y, s)

    write(left, 86, "A U D I O    /    T R A N S C R I P T I O N", sans, 13, accent)
    write(right, 86, "RESEARCH DRAFT     •     CONCERT PITCH", sans, 13, accent, True)
    line(107)
    write(left, 185, "Gustav Mahler", italic, 38, accent)
    write(left - 3, 273, "Symphony No. 2", serif, 89)
    write(left, 333, "DuPage Symphony Orchestra   /   Barbara Schubert, conductor", serif, 25)
    write(
        left,
        367,
        "Edman Memorial Chapel, Wheaton   ·   22 May 2004   ·   Recorded by Eric Pancer",
        sans,
        15,
    )
    for x, s in [
        (left, "MOVEMENT"),
        (right - 178, "AUDIO"),
        (right - 91, "BARS"),
        (right, "PDF PAGE"),
    ]:
        write(x, 452, s, sans, 12, accent, x != left)
    line(471)
    page = 2
    links = []
    for j, m in enumerate(movements):
        y = 516 + 65 * j
        idx, title = m["subtitle"].split(". ", 1)
        write(left, y, idx, serif, 23, accent)
        write(left + 56, y, title, serif, 25)
        mm, ss = divmod(round(m["seconds"]), 60)
        write(right - 178, y, f"{mm}:{ss:02}", sans, 16, ink, True)
        write(right - 91, y, str(m["bars"]), sans, 16, ink, True)
        write(right, y, str(page), sans, 16, accent, True)
        links.append((page - 1, (left, h - y - 15, right, h - y + 30)))
        page += m["pages"]
        line(y + 20)
    write(left, 875, "Reading the draft", italic, 32, accent)
    notes = [
        "Blue time marks refer to the start of each audio track. Bar numbers follow the inferred",
        "pulse and may differ from published editions. Empty staves disappear between systems.",
        "Each staff groups a section. The vocal staves combine solo and choral lines without text.",
        "",
        "The transcription was generated from the recording alone. Expect missing inner parts,",
        "spurious entries, incorrect instruments and changes of meter. Consult a published score",
        "before using these pages in rehearsal.",
    ]
    for i, s in enumerate(notes):
        write(left, 914 + 23 * i, s, serif, 19)
    line(1102)
    write(
        left,
        1130,
        "DuPage Symphony Orchestra with vocal soloists and chorus   /   Internet Archive, dupageso-2004-05-22",
        sans,
        13,
        accent,
    )
    c.save()
    return PdfReader(buf), links


def main():
    ms = [json.loads((OUT / str(i) / "summary.json").read_text()) for i in range(1, 6)]
    front, links = cover(ms)
    pdf = PdfWriter()
    pdf.append(front, outline_item="Contents")
    for i, m in enumerate(ms, 1):
        pdf.append(OUT / str(i) / "score.pdf", outline_item=m["subtitle"])
    for page, rect in links:
        pdf.add_annotation(0, Link(rect=rect, target_page_index=page))
    pdf.add_metadata(
        {
            "/Title": "Mahler • Symphony No. 2 | Automatic transcription draft",
            "/Subject": "DuPage Symphony Orchestra conducted by Barbara Schubert, 22 May 2004",
        }
    )
    path = OUT / "Mahler-2-draft.pdf"
    pdf.write(path)
    print(path, len(pdf.pages), "pages")
    assert all(len(p.get_contents().get_data()) > 100 for p in PdfReader(path).pages)


if __name__ == "__main__":
    main()
