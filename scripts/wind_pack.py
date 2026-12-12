"""One suite for the players and a separate, reproducible engineering archive."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

from edition.press import GRAY, INK, SEA, H, M, W, device, fonts, rule, text

from .chorale_eval import OTHER, PIECES, SOURCE, TARGET, TRACKS
from .wind_book import ROOT
from .wind_study import MIX, NAME
from .wind_study import OUT as STUDY
from .wind_study import TRACKS as STUDY_TRACKS


def notes():
    fonts()
    c = Canvas(
        str(ROOT / "Performance-notes.pdf"), pagesize=A4, invariant=1, initialFontName="Sans"
    )
    c.setTitle("Four Chorales for Wind Quartet — Performance notes")
    text(c, M, 42, "WIND QUARTET", "Bold", 8.5, SEA, space=1.6)
    text(c, W - M, 42, "PERFORMANCE NOTES", "Bold", 8.5, SEA, 1, 1.3)
    rule(c, M, W / 2 - 9, 54)
    rule(c, W / 2 + 9, W - M, 54)
    device(c, W / 2, 54, 0.85)
    text(c, W / 2, 102, "Four Chorales", "Roman", 34, INK, 0.5)
    y = 143

    def para(title, copy):
        nonlocal y
        text(c, M, y, title.upper(), "Bold", 9, SEA, space=1.1)
        y += 22
        for line in simpleSplit(copy, "Roman", 13, W - 2 * M - 5):
            text(c, M, y, line, "Roman", 13)
            y += 16.5
        y += 17

    para(
        "At the stand",
        "The four books are for oboe, clarinet in B-flat, horn in F and trombone. Choose the concert score for sounding pitches or the transposed score to see what the players read. Each work fits on one A4 page. Print at actual size.",
    )
    para(
        "Pulse and breathing",
        "The opening tempos come from the performances. Agree on a common release at each fermata. When a rest follows, leave room for the rest and cue the next entrance together. The fermatas reflect the recorded phrasing and are editorial. Dynamics, slurs and details of articulation are left to the players.",
    )
    para(
        "Reading the parts",
        "In Crüger, keep the quarter pulse through the changes of meter. Feel the longer bars in groups of three quarters. At bar 10, beat 4, the trombone plays F3 as heard in the recording. The source setting gives D3. The tuba in the alternate setting plays D2 there.",
    )
    para(
        "Keys and voicing",
        "Drese uses a G major signature here. The source writes the sharps individually. Gesius retains the natural sixth of D Dorian. In the alternate scorings, the flute carries the melody an octave higher and the tuba takes the bass an octave lower.",
    )
    para(
        "Alternate quartets",
        "Crüger pairs the two woodwinds with trombone and tuba. Drese places a flute on the top line, and Gesius a trumpet in B-flat. Use all four parts from the same folder. The recordings were interpreted separately, so tempo indications can differ.",
    )
    assert y < 691, y
    rule(c, M, W - M, 691)
    text(c, M, 713, "SOURCE AND CREDITS", "Bold", 8.4, SEA, space=1.1)
    for i, line in enumerate(
        [
            "ChoraleBricks v1.0.1 by Stefan Balke, Axel Berndt and Meinard Müller, 2025.",
            "The recordings were mixed, transcribed, rhythmically interpreted, transposed and newly engraved.",
            "Source material licensed under Creative Commons Attribution 4.0 International.",
        ]
    ):
        text(c, M, 732 + i * 13, line, "Sans", 9.1, GRAY)
    for x, label, url in [
        (M, "doi.org/10.5281/zenodo.15463260", "https://doi.org/10.5281/zenodo.15463260"),
        (
            W - M - 179,
            "creativecommons.org/licenses/by/4.0/",
            "https://creativecommons.org/licenses/by/4.0/",
        ),
    ]:
        text(c, x, 780, label, "Sans", 9.1, SEA)
        c.linkURL(url, (x, H - 786, x + 179, H - 769))
    c.showPage()
    c.save()


def pack(target, files):
    with ZipFile(target, "w", ZIP_DEFLATED) as z:
        hashes = []
        for label, path in sorted(files.items()):
            z.write(path, label)
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + label)
        z.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
    with ZipFile(target) as z:
        assert z.testzip() is None
    print(target, target.stat().st_size)


def main():
    notes()
    pack(
        ROOT.parent / "Four-Chorales.zip",
        {
            str(p.relative_to(ROOT)): p
            for p in ROOT.rglob("*")
            if p.suffix in (".pdf", ".musicxml", ".mid")
        },
    )
    pack(
        ROOT.parent / "Telemann-study.zip",
        {
            str(p.relative_to(STUDY)): p
            for p in STUDY.rglob("*")
            if p.suffix in (".pdf", ".musicxml", ".mid")
        },
    )
    files = {}

    def add(f):
        f = Path(f)
        files[str(f)] = f

    for pattern in [
        "docs/research/wind.md",
        "LICENSE",
        "requirements.txt",
        "pyproject.toml",
        "edition/*.py",
        "orchestra/*.py",
        "scripts/wind*.py",
        "scripts/chorale*.py",
        "scripts/models.sha256",
        "scripts/fetch.py",
        "tests/test_*chorale.py",
        "tests/test_interpret.py",
        "tests/test_wind_edition.py",
        "weights/chorale.npz",
        "outputs/candidate/grading/**/*",
        "outputs/candidate/input/*.wav",
        "runs/schema/*.xsd",
        "outputs/Wind-Quartet/Audit.json",
        "outputs/Telemann-study/Audit.json",
        "runs/press/reserve-*.sha256",
        "runs/press/reserve-proof/Concert-score.musicxml",
        "runs/press/reserve-audit.json",
    ]:
        for p in Path(".").glob(pattern):
            if p.is_file() and "__pycache__" not in p.parts:
                add(p)
    for f in [
        *(Path("runs/chorale") / f"{s}.wav" for s in ["1", "2", "3", "alt1", "alt2", "alt3"]),
        MIX,
        TARGET / "input/quartet.wav",
    ]:
        add(f)
        add(Path("runs/chorale/acoustic") / (hashlib.sha256(f.read_bytes()).hexdigest() + ".npz"))
    for name, tracks in [*zip(PIECES, [set(TRACKS + row) for row in OTHER]), (NAME, STUDY_TRACKS)]:
        add(SOURCE / name / (name + ".musicxml"))
        for t in tracks:
            add(SOURCE / name / "annotations" / (t + "_notes.csv"))
    for base in [ROOT, STUDY]:
        for p in base.rglob("*"):
            if p.suffix in (".ly", ".json"):
                add(p)
    pack(ROOT.parent / "Wind-Transcription-Research.zip", files)


if __name__ == "__main__":
    main()
