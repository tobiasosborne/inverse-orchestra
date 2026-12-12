"""Vector typography on A4, with one-piece leaves and navigable part books."""

import itertools
from io import BytesIO
from math import pi, sin
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .notation import full_name

W, H = A4
M = 16 * 72 / 25.4
INK = "#132832"
SEA = "#14545A"
COPPER = "#985129"
GRAY = "#475556"
PAPER = "#FAF8F1"
FACES = {
    "Roman": "ebgaramond/EBGaramond12-Regular.ttf",
    "Italic": "ebgaramond/EBGaramond12-Italic.ttf",
    "Sans": "lato/Lato-Regular.ttf",
    "Bold": "lato/Lato-Bold.ttf",
}


def fonts():
    for face, f in FACES.items():
        if face not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(face, str(Path("/usr/share/fonts/truetype") / f)))


def text(c, x, y, label, font, pt, col=INK, align=0, space=0):
    width = pdfmetrics.stringWidth(label, font, pt) + max(0, len(label) - 1) * space
    t = c.beginText(x - width * align, H - y)
    t.setFont(font, pt)
    t.setFillColor(HexColor(col))
    t.setCharSpace(space)
    t.textOut(label)
    t.setCharSpace(0)
    c.drawText(t)


def rule(c, x, x2, y, col=SEA, width=0.5):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(col))
    c.line(x, H - y, x2, H - y)


def device(c, x, y, s=1, col=COPPER):
    c.saveState()
    c.translate(x, H - y)
    c.scale(s, s)
    c.setFillColor(HexColor(col))
    for a in range(4):
        c.rotate(90)
        p = c.beginPath()
        p.moveTo(0, 0.8)
        p.curveTo(-1.3, 1.9, -1.7, 4.2, 0, 6)
        p.curveTo(1.7, 4.2, 1.3, 1.9, 0, 0.8)
        p.close()
        c.drawPath(p, fill=1, stroke=0)
    c.restoreState()


def header(ed, kind, solo=None):
    fonts()
    buf = BytesIO()
    c = Canvas(buf, pagesize=A4, invariant=1, initialFontName="Sans")
    w = ed.work
    label = full_name(solo, True).replace("♭", "-flat") if solo is not None else kind
    series = "WIND QUARTET" if len(ed.parts) == 4 else "CHAMBER MUSIC"
    strings = ed.info.get("ensemble") == "strings"
    if strings:
        series = "STRING QUARTET" if len(ed.parts) == 4 else "CHAMBER STRINGS"
    text(
        c, M, 37, series + ("    /    " + w.number if w.number else ""), "Bold", 8, SEA, space=1.35
    )
    text(c, W - M, 37, label.upper(), "Bold", 8.6, SEA, 1, 1.1)
    y = 47
    rule(c, M, W / 2 - 9, y)
    rule(c, W / 2 + 9, W - M, y)
    device(c, W / 2, y, 0.8)
    pt = min(29, 500 * 1000 / pdfmetrics.stringWidth(w.title, "Roman", 1000))
    text(c, W / 2, 80, w.title, "Roman", pt, INK, 0.5)
    if w.melody:
        text(
            c, W / 2, 100, w.melody if strings else "Melody by " + w.melody, "Italic", 13, GRAY, 0.5
        )
    rule(c, M, W - M, H - 43, GRAY, 0.32)
    if strings and w.source:
        text(
            c,
            M,
            H - 30,
            "Transcribed from QuartSet   ·   E. Rumbold & G. Tzanetakis   ·   CC BY 4.0",
            "Sans",
            7.5,
            GRAY,
        )
        text(c, W - M, H - 30, "doi.org/10.5281/zenodo.15708701", "Sans", 7.5, GRAY, 1)
        c.linkURL("https://doi.org/10.5281/zenodo.15708701", (W - M - 135, 25, W - M, 40))
    elif w.source:
        text(
            c,
            M,
            H - 30,
            "Transcribed from ChoraleBricks   ·   S. Balke, A. Berndt & M. Müller   ·   CC BY 4.0",
            "Sans",
            7.5,
            GRAY,
        )
        text(c, W - M, H - 30, "doi.org/10.5281/zenodo.15463260", "Sans", 7.5, GRAY, 1)
        c.linkURL(
            "https://doi.org/10.5281/zenodo.15463260", (W - M - 135, 25, W - M, 40), relative=0
        )
        c.linkURL(
            "https://creativecommons.org/licenses/by/4.0/", (M + 222, 25, M + 277, 40), relative=0
        )
    else:
        text(c, M, H - 30, label, "Sans", 8, GRAY)
    c.showPage()
    c.save()
    return PdfReader(buf).pages[0]


def leaf(ed, raw, dest, kind, solo=None):
    src = PdfReader(raw)
    if len(src.pages) != 1:
        raise ValueError(f"{raw} requires {len(src.pages)} pages")
    book = PdfWriter()
    page = book.add_page(src.pages[0])
    page.merge_page(header(ed, kind, solo))
    book.add_metadata(
        {
            "/Title": ed.work.title + " — " + (full_name(solo, True) if solo is not None else kind),
            "/Author": ed.work.melody,
            "/Subject": ed.work.source,
        }
    )
    book.write(dest)


def ornament(c, ed):
    # Four engraved ribbons follow the relative pitch contour of the opening.
    c.saveState()
    c.translate(M, H - 360)
    for j, k in enumerate(ed.parts):
        notes = [ch.notes[0].pitch for ch in ed.score.parts[k][:14]]
        center = sum(notes) / len(notes)
        d = (W - 2 * M) / (len(notes) - 1)
        c.setStrokeColor(HexColor([SEA, COPPER, INK, "#61837E"][j % 4]))
        c.setLineWidth(0.38)
        for strand in range(17):
            offset = strand / 16 - 0.5
            values = [
                (1.5 - j) * 22
                + (p - center) * 3.1
                + 21 * sin(2 * pi * i / (len(notes) - 1) + j * 0.86)
                + offset * (14 + 12 * sin(i * 0.88 + j))
                for i, p in enumerate(notes)
            ]
            path = c.beginPath()
            path.moveTo(0, values[0])
            for i, (y, z) in enumerate(itertools.pairwise(values)):
                path.curveTo(d * (i + 0.48), y, d * (i + 0.52), z, d * (i + 1), z)
            c.drawPath(path)
    c.restoreState()


def cover(eds, kind):
    fonts()
    buf = BytesIO()
    c = Canvas(buf, pagesize=A4, invariant=1, initialFontName="Sans")
    c.setFillColor(HexColor(PAPER))
    c.rect(0, 0, W, H, stroke=0, fill=1)
    x = M + 5
    rule(c, x, W - x, 54, SEA, 0.9)
    text(c, x, 76, "CHAMBER MUSIC", "Bold", 8.4, SEA, space=1.7)
    text(c, W - x, 76, kind.upper(), "Bold", 8.4, SEA, 1, 1.7)
    device(c, W / 2, 126, 1.4)
    text(c, W / 2, 198, "Four Chorales", "Roman", 61, INK, 0.5)
    text(c, W / 2, 234, "for wind quartet", "Italic", 26, SEA, 0.5)
    ornament(c, eds[0])
    text(c, x, 493, "CONTENTS", "Bold", 8.2, SEA, space=1.8)
    for i, ed in enumerate(eds):
        y = 538 + 45 * i
        rule(c, x, W - x, y - 26, "#B9BEB4", 0.5)
        text(c, x, y, ed.work.number, "Sans", 10, COPPER)
        text(c, x + 35, y, ed.work.title, "Roman", 18.5)
        text(c, W - x, y, ed.work.melody, "Italic", 12.5, GRAY, 1)
    rule(c, x, W - x, 692, "#B9BEB4", 0.5)
    names = "     ·     ".join(full_name(k, True).replace("♭", "-flat") for k in eds[0].parts)
    text(c, W / 2, 758, names, "Sans", 10, SEA, 0.5, 0.5)
    rule(c, x, W - x, 786, SEA, 0.9)
    c.showPage()
    c.save()
    return PdfReader(buf).pages[0]


def bind(eds, sources, kind, path):
    out = PdfWriter()
    out.add_page(cover(eds, kind))
    for ed, src in zip(eds, sources):
        out.append(src, outline_item=ed.work.number + "   " + ed.work.title)
    out.add_metadata(
        {"/Title": "Four Chorales for Wind Quartet — " + kind, "/Subject": eds[0].work.source}
    )
    out.write(path)
