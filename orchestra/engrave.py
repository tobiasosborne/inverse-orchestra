"""LilyPond engraving with timestamped rehearsal cues and condensed empty desks."""

import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .notation import Q, tokens
from .parts import ORDER, PARTS, PERC

TONICS = {
    "major": ["ges", "des", "aes", "ees", "bes", "f", "c", "g", "d", "a", "e", "b", "fis"],
    "minor": ["ees", "bes", "f", "c", "g", "d", "a", "e", "b", "fis", "cis", "gis", "dis"],
}
LETTERS = "cdefgab"
NATURAL = (0, 2, 4, 5, 7, 9, 11)


def spell(p, key):
    """Choose the closest spelling to the estimated key, including Cb and E#."""
    choice = []
    for j, natural in enumerate(NATURAL):
        alter = (p - natural + 6) % 12 - 6
        if abs(alter) > 1:
            continue
        implied = int("fcgdaeb".index(LETTERS[j]) < key) - int("beadgcf".index(LETTERS[j]) < -key)
        cost = (
            abs(alter - implied) + 0.35 * abs(alter) + 0.1 * (alter * (1 if key >= 0 else -1) < 0)
        )
        choice.append((cost, LETTERS[j], alter, (p - alter) // 12 - 1))
    return min(choice)[1:]


def pitch(p, key):
    name, alt, octave = spell(p, key)
    return (
        name
        + {-1: "es", 0: "", 1: "is"}[alt]
        + ("'" * max(0, octave - 3))
        + ("," * max(0, 3 - octave))
    )


def cue(seconds):
    m, s = divmod(max(0, round(seconds)), 60)
    return f"{m}:{s:02}"


def esc(value):
    return str(value).replace("\\", " ").replace('"', "'").replace("\n", " ")


def layer(seq, k, key, begin, finish, dyn=None, lower=False, unit=4):
    out = []
    for tok in seq:
        if tok.tuplet and tok.start % Q == 0:
            out.append(r"\tuplet 3/2 {")
        if not tok.chord:
            sym = "s" if lower else "r"
        elif k == PERC:
            sym = "c'"
        else:
            ps = [pitch(n.pitch, key) for n in tok.chord.notes]
            sym = ps[0] if len(ps) == 1 else "<" + " ".join(ps) + ">"
        sym += str(tok.denom * unit // 4) + "." * tok.dot
        if tok.chord:
            if any(n.roll for n in tok.chord.notes):
                sym += ":64" if tok.denom * unit // 4 >= 32 else ":32"
            if tok.tie_out:
                sym += "~" if tok.start + tok.duration < finish else r"\laissezVibrer"
            if tok.tie_in and tok.start == begin:
                sym += r"\repeatTie"
            if not tok.tie_in and not tok.tie_out and all(n.detached for n in tok.chord.notes):
                sym += "-."
            if dyn and not tok.tie_in:
                sym += chr(92) + dyn
                dyn = None
        out.append(sym)
        if tok.tuplet and (tok.start + tok.duration) % Q == 0:
            out.append("}")
    return " ".join(out)


def music(score, k, lo, hi):
    g = score.grid
    chords = score.parts[k]
    bars = g.bars
    rows = [[], []]
    any_two = False
    for j in range(lo, hi):
        a, b = map(int, bars[j : j + 2])
        active = [c for c in chords if c.b > a and c.a < b]
        two = any(c.voice for c in active)
        any_two |= two
        if not active:
            top = f"R1*{(b - a) // Q}/{g.unit}"
        else:
            top = layer(
                tokens(active, g, a, b, 0),
                k,
                score.key,
                bars[lo],
                bars[hi],
                score.dynamics.get(a),
                unit=g.unit,
            )
        rows[0].append((r"\voiceOne " if two else r"\oneVoice ") + top + " |")
        low = (
            layer(
                tokens(active, g, a, b, 1),
                k,
                score.key,
                bars[lo],
                bars[hi],
                lower=True,
                unit=g.unit,
            )
            if two
            else f"s1*{(b - a) // Q}/{g.unit}"
        )
        rows[1].append(low + " |")
    first = "\n".join(rows[0])
    if not any_two:
        return first
    return (
        r"<< \new Voice { " + first + r" } \new Voice { \voiceTwo " + "\n".join(rows[1]) + " } >>"
    )


def timing(score, lo, hi):
    g = score.grid
    lines = [rf"\set Score.currentBarNumber = #{lo + 1}"]
    meter = tempo = None
    for j in range(lo, hi):
        a, b = map(int, g.bars[j : j + 2] // Q)
        if b - a != meter:
            meter = b - a
            lines.append(rf"\time {meter}/{g.unit}")
        if (j - lo) % 4 == 0:
            stop = g.bars[min(hi, j + 4)] // Q
            qpm = round(60 / np.median(np.diff(g.times[a:stop])))
            lines.append(
                r'\mark \markup \with-color #(rgb-color 0.13 0.32 0.39) \small \box "'
                + cue(g.times[a])
                + '"'
            )
            if tempo is None or abs(qpm - tempo) > 0.19 * tempo:
                lines.append(rf"\tempo {g.unit} = {qpm}")
                tempo = qpm
        lines.append(f"s1*{meter}/{g.unit}")
    lines.append(r'\bar "|."' if hi == len(g.bars) - 1 else r'\bar "||"')
    return "\n".join(lines)


def source(score, title, subtitle, credit, lo, hi):
    start, end = score.grid.bars[[lo, hi]]
    groups = defaultdict(list)
    for k in ORDER:
        if not any(c.a < end and c.b > start for c in score.parts.get(k, [])):
            continue
        p = PARTS[k]
        ctx = "RhythmicStaff" if k == PERC else "Staff"
        setup = rf'\clef "{p.clef}"'
        if k != PERC:
            setup += rf" \key {TONICS[score.mode][score.key + 6]} \{score.mode}"
        groups[p.family].append(rf'''\new {ctx} \with {{
    instrumentName = \markup \small "{p.name}"
    shortInstrumentName = \markup \small "{p.short}"
  }} {{
    {setup}
    {music(score, k, lo, hi)}
  }}''')
    blocks = [
        "\\new StaffGroup <<\n" + "\n".join(staves) + "\n>>" if len(staves) > 1 else staves[0]
        for staves in groups.values()
    ]
    header = (
        rf'''title = "{esc(title)}"
    subtitle = "{esc(subtitle)}"
    subsubtitle = \markup \small "{esc(credit)}"'''
        if lo == 0
        else ""
    )
    return rf'''\version "2.25.12"
#(set-global-staff-size 17)
#(set-default-paper-size "a3")
\paper {{
  top-margin = 15\mm
  bottom-margin = 16\mm
  left-margin = 18\mm
  right-margin = 17\mm
  indent = 24\mm
  short-indent = 13\mm
  ragged-last-bottom = ##f
  ragged-bottom = ##f
  print-first-page-number = ##t
  system-system-spacing.basic-distance = #19
  oddHeaderMarkup = \markup \fill-line {{
    \smallCaps \small "{esc(subtitle)}" \small \concat {{ "Bars {lo + 1}–{hi}    /    " \fromproperty #'page:page-number-string }}
  }}
  evenHeaderMarkup = \oddHeaderMarkup
  oddFooterMarkup = \markup \fill-line {{
    \with-color #(rgb-color 0.13 0.32 0.39) \small "AUDIO TRANSCRIPTION     /     CONCERT PITCH     /     DRAFT"
    \small "{esc(title)}"
  }}
  evenFooterMarkup = \oddFooterMarkup
}}
\header {{
    {header}
    tagline = ##f
}}
\score {{
 <<
  \new Devnull {{
    {timing(score, lo, hi)}
  }}
  {chr(10).join(blocks)}
 >>
 \layout {{
   \context {{ \Staff \RemoveAllEmptyStaves }}
   \context {{ \RhythmicStaff \RemoveAllEmptyStaves }}
   \context {{ \Score
     \override BarNumber.break-visibility = ##(#f #f #t)
     \override RehearsalMark.self-alignment-X = #LEFT
     \override RehearsalMark.padding = #2
     \override MetronomeMark.padding = #2
     \override SpacingSpanner.common-shortest-duration = #(ly:make-moment 1/8)
   }}
 }}
}}
'''


def compile_file(path):
    import lilypond

    with path.with_suffix(".log").open("w") as log:
        proc = subprocess.run(
            [lilypond.executable(), "-dno-point-and-click", "--pdf", "-o", path.stem, path.name],
            check=False,
            cwd=path.parent,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise RuntimeError(f"LilyPond failed. See {path.with_suffix('.log')}")
    return path.with_suffix(".pdf")


def render(score, out, title, subtitle, credit, workers=6):
    from pypdf import PdfReader, PdfWriter

    path = Path(out) / "lilypond"
    path.mkdir(exist_ok=True, parents=True)
    total = len(score.grid.bars) - 1
    files = []
    lo = 0
    while lo < total:
        if total - lo <= 84:
            hi = total
        else:

            def split_cost(j, lo=lo):
                cut = score.grid.bars[j]
                return (
                    sum(c.a < cut < c.b for cs in score.parts.values() for c in cs)
                    + abs(j - lo - 64) * 0.08
                )

            hi = min(range(lo + 50, lo + 73), key=split_cost)
        ly = path / f"bars-{lo + 1:04}.ly"
        ly.write_text(source(score, title, subtitle, credit, lo, hi))
        files.append(ly)
        lo = hi
    book = PdfWriter()
    with ThreadPoolExecutor(workers) as pool:
        for ly, pdf in zip(files, pool.map(compile_file, files)):
            book.append(PdfReader(pdf), outline_item="Bar " + str(int(ly.stem.split("-")[-1])))
    book.add_metadata(
        {
            "/Title": title + " • " + subtitle,
            "/Subject": "Automatic transcription from audio • draft",
        }
    )
    book.write(Path(out) / "score.pdf")
    return len(book.pages)
