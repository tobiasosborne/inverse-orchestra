"""Engrave concert, conductor and player views of the same bar tokens."""

from orchestra.chorale_parts import CATALOG
from orchestra.pulse import Q

from .notation import TONICS, beam_groups, clef, transposition


def staff(ed, k, written, solo):
    tr = transposition(k, written)
    key = tr.key(ed.score.key)
    label = CATALOG[k].name
    if tr.label:
        name = rf'\markup \center-column {{ "{label}" \small "{tr.label.replace("♭", "-flat")}" }}'
    else:
        name = f'"{label}"'
    settings = (
        f'instrumentName = {name}\n    shortInstrumentName = "{CATALOG[k].short}"'
        if not solo
        else ""
    )
    music = [
        rf'\clef "{clef(k, written)}"',
        rf"\key {TONICS[ed.score.mode][key + 6]} \{ed.score.mode}",
        r"\numericTimeSignature",
        r"\autoBeamOff",
    ]
    breaks = ed.part_breaks if solo else ed.breaks
    for i, meter in enumerate(ed.meters):
        if not i or meter != ed.meters[i - 1]:
            music.append(rf"\time {meter[0]}/{meter[1]}")
        if not i:
            if ed.pickup:
                music.append(rf"\partial 4*{ed.pickup}/{Q}")
            if solo or k == ed.parts[0]:
                music.append(rf"\tempo 4 = {ed.tempo}")
        seq = ed.notes[k, i]
        beams = beam_groups(seq, meter, ed.bars[i])
        bar = []
        for j, tok in enumerate(seq):
            graces = ed.graces(k, tok)
            if graces:
                tones = [
                    g["step"]
                    + "is" * g["alter"]
                    + "es" * (-g["alter"])
                    + "'" * max(0, g["octave"] - 3)
                    + "," * max(0, 3 - g["octave"])
                    + "16"
                    for g in graces
                ]
                if len(tones) > 1:
                    tones[0] += "["
                    tones[-1] += "]"
                bar.append(r"\grace { " + " ".join(tones) + " }")
            note = "r"
            if (
                ed.info.get("ensemble") == "strings"
                and len(seq) == 1
                and not tok.chord
                and (not ed.pickup or i)
            ):
                note = "R"
            if tok.chord:
                step, alter, octave = ed.pitch(tok.chord, tr)
                note = (
                    step
                    + ("is" * alter if alter >= 0 else "es" * (-alter))
                    + "'" * max(0, octave - 3)
                    + "," * max(0, 3 - octave)
                )
            note += str(tok.denom) + "." * tok.dot
            dynamic = ed.info.get("expression", {}).get(str(k), {}).get(str(tok.start))
            wedge, slur, detached = ed.gestures(k, tok)
            if detached:
                note += "-."
            if slur:
                note += "(" if slur == "start" else ")"
            if dynamic and tok.chord:
                note += chr(92) + dynamic
            if wedge == "crescendo":
                note += r"\<"
            if wedge == "stop" and not dynamic:
                note += r"\!"
            if tok.tie_out:
                note += "~"
            if ed.fermata(tok):
                note += r"\fermata"
            note += {"begin": "[", "end": "]"}.get(beams.get(j), "")
            bar.append(note)
        if i != ed.size - 1:
            bar.append("|")
            bar.append(r"\break" if i + 1 in breaks else r"\noBreak")
        else:
            bar.append(r'\bar "|."')
        music.append(" ".join(bar))
    return (
        "\\new Staff \\with {\n    " + settings + "\n  } {\n    " + "\n    ".join(music) + "\n  }"
    )


def source(ed, written=False, solo=None, scale=1.0):
    single = solo is not None
    nsys = 1 + len(ed.part_breaks if single else ed.breaks)
    if single:
        size = 22
        body = staff(ed, solo, written, True)
    else:
        size = min(18.0, 17.5 * (3 / nsys) ** 0.52 * (4 / len(ed.parts)) ** 0.45)
        body = (
            "\\new StaffGroup <<\n"
            + "\n".join(staff(ed, k, written, False) for k in ed.parts)
            + "\n>>"
        )
    return rf"""\version "2.24.0"
% {ed.work.title}  /  {ed.work.melody}
% {ed.work.source}
#(set-global-staff-size {size * scale:.2f})
\header {{ tagline = ##f }}
\paper {{
  #(set-paper-size "a4")
  left-margin = 16\mm
  right-margin = 16\mm
  top-margin = {47 if single else 42}\mm
  bottom-margin = {31 if single else 22}\mm
  print-page-number = ##f
  ragged-right = ##f
  ragged-last-bottom = ##f
  top-system-spacing.basic-distance = #10
  system-system-spacing.minimum-distance = #10
  system-system-spacing.basic-distance = #16
  system-system-spacing.padding = #3
}}
\score {{
  {body}
  \layout {{
    indent = {0 if single else 23}\mm
    short-indent = {0 if single else 10}\mm
    \context {{
      \Score
      \override BarNumber.break-visibility = ##(#f #f #t)
      \override BarNumber.font-size = #-1
      \override BarNumber.padding = #1.3
      \override MetronomeMark.font-size = #-1
      \override MetronomeMark.padding = #2
      \override SpacingSpanner.common-shortest-duration = #(ly:make-moment 1/8)
    }}
  }}
}}
"""
