"""One score, two typesetters. Keep the pickup in the prevailing meter."""

import xml.etree.ElementTree as ET
from io import BytesIO

from .chorale_parts import CATALOG
from .engrave import TONICS, compile_file, layer
from .export import midi, node, xml
from .notation import tokens


def musicxml(score, info, path):
    f = BytesIO()
    xml(score, f, "Chorale", "Concert pitch", "", catalog=CATALOG, order=score.parts)
    root = ET.fromstring(f.getvalue())
    root.remove(root.find("identification"))
    root.find("movement-title").text = "Chorale"
    for part in root.findall("part"):
        for i, bar in enumerate(part.findall("measure")):
            if info["pickup"]:
                bar.set("number", str(i))
                if i == 0:
                    bar.set("implicit", "yes")
            if i == 0:
                bar.find("attributes/time/beats").text = str(info["meter"])
            elif bar.find("attributes/time") is not None:
                bar.remove(bar.find("attributes"))
            for direction in bar.findall("direction"):
                if direction.find("direction-type/rehearsal") is not None:
                    bar.remove(direction)
        if info["fermata"]:
            final = part.findall("measure/note[pitch]")[-1]
            marks = final.find("notations")
            if marks is None:
                marks = node(final, "notations")
            node(marks, "fermata")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def lilypond(score, info):
    g = score.grid
    staves = []
    for k, chords in score.parts.items():
        instrument = CATALOG[k]
        music = []
        if not staves:
            music.append(rf"\tempo 4 = {round(60 / info['pulse_seconds'])}")
        if info["pickup"]:
            music.append(rf"\partial 4*{info['pickup']}")
        for a, b in zip(g.bars, g.bars[1:]):
            bar = []
            for tok in tokens(chords, g, a, b, 0):
                name = layer([tok], k, score.key, a, b)
                if tok.tie_out and tok.start + tok.duration == b:
                    name = name.replace(r"\laissezVibrer", "~")
                if info["fermata"] and tok.chord is chords[-1] and not tok.tie_out:
                    name += r"\fermata"
                bar.append(name)
            music.append(" ".join(bar) + " |")
        staves.append(rf'''\new Staff \with {{
      instrumentName = "{instrument.name}"
      shortInstrumentName = "{instrument.short}"
    }} {{
      \clef "{instrument.clef}"
      \key {TONICS[score.mode][score.key + 6]} \{score.mode}
      \numericTimeSignature \time {info["meter"]}/4
      {chr(10).join(music)}
      \bar "|."
    }}''')
    return rf"""\version "2.24.0"
#(set-global-staff-size 17)
\header {{
  title = "Chorale"
  subtitle = "Concert pitch"
  tagline = ##f
}}
\paper {{
  #(set-paper-size "a4")
  left-margin = 15\mm
  right-margin = 15\mm
  top-margin = 13\mm
  bottom-margin = 14\mm
  ragged-last-bottom = ##f
  system-system-spacing.basic-distance = #19
  markup-system-spacing.basic-distance = #13
}}
\score {{
  \new StaffGroup <<
    {chr(10).join(staves)}
  >>
  \layout {{
    indent = 23\mm
    short-indent = 10\mm
    \context {{
      \Score
      \override BarNumber.break-visibility = ##(#f #f #t)
      \override SpacingSpanner.common-shortest-duration = #(ly:make-moment 1/8)
    }}
  }}
}}
"""


def publish(score, info, out):
    musicxml(score, info, out / "score.musicxml")
    midi(score, out / "score.mid", catalog=CATALOG, order=score.parts, meter=info["meter"])
    ly = out / "score.ly"
    ly.write_text(lilypond(score, info))
    compile_file(ly)
