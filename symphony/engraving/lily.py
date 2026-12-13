"""LilyPond sources for a concert conductor book and transposed player parts."""

import os
import re
import subprocess
from itertools import groupby
from pathlib import Path

from orchestra.parts import PERC

from ._files import output_file
from .clefs import clef_changes
from .expressive import expression_events, lily_commands, lily_voice
from .pitch import (
    NATURALS,
    STEPS,
    key_tonic,
    part_id,
    part_name,
    short_name,
    transposition,
)
from .rhythm import WHOLE, bar_tokens, rest_runs
from .tempo import rehearsal_marks, visible_tempos

_VOICE_STYLE = ("voiceOne", "voiceTwo", "voiceThree", "voiceFour")
_DRUMS = (
    "acousticbassdrum",
    "bassdrum",
    "sidestick",
    "acousticsnare",
    "handclap",
    "electricsnare",
    "lowfloortom",
    "closedhihat",
    "highfloortom",
    "pedalhihat",
    "lowtom",
    "openhihat",
    "lowmidtom",
    "himidtom",
    "crashcymbala",
    "hightom",
    "ridecymbala",
    "chinesecymbal",
    "ridebell",
    "tambourine",
    "splashcymbal",
    "cowbell",
    "crashcymbalb",
    "vibraslap",
    "ridecymbalb",
    "openhibongo",
    "openlobongo",
    "mutehiconga",
    "openhiconga",
    "openloconga",
    "hitimbale",
    "lotimbale",
    "hiagogo",
    "loagogo",
    "cabasa",
    "maracas",
    "shortwhistle",
    "longwhistle",
    "shortguiro",
    "longguiro",
    "claves",
    "hiwoodblock",
    "lowoodblock",
    "mutecuica",
    "opencuica",
    "mutetriangle",
    "opentriangle",
)


def _quoted(text):
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text))
    return '"' + cleaned.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _pitch(step, alter, octave=None):
    accidental = "is" * max(alter, 0) + "es" * max(-alter, 0)
    if octave is None:
        return step.lower() + accidental
    suffix = "'" * max(0, octave - 3) + "," * max(0, 3 - octave)
    return step.lower() + accidental + suffix


def _key(fifths, mode):
    step, pc = key_tonic(fifths, mode)
    alteration = (pc - NATURALS[step] + 6) % 12 - 6
    return rf"\key {_pitch(STEPS[step], alteration)} \{mode}"


def _scaled(text, ticks):
    return f"{text}1*{ticks}/{WHOLE}"


def _drum_token(key):
    return _DRUMS[key - 35] if 35 <= key <= 81 else "tamtam"


def _token(token, interval, bar, hidden, drum):
    duration = token.value.lily + "." * token.value.dots
    chord = token.chord
    if chord is None:
        return ("s" if hidden else "r") + duration
    detached = token.start == chord.start and all(tone.note.detached for tone in chord.tones)
    pitch = []
    unsupported = []
    for tone in chord.tones:
        if drum:
            sounding = tone.attack.pitch
            name = _drum_token(sounding)
            if name == "tamtam":
                unsupported.append(sounding)
        else:
            name = _pitch(
                *interval.spell(
                    tone.attack.pitch, bar.fifths, bar.mode, spelling=tone.note.spelling
                )
            )
        if not detached and token.start == chord.start and tone.note.detached:
            name += r"-\staccato"
        pitch.append(name)

    text = pitch[0] if len(pitch) == 1 else "<" + " ".join(pitch) + ">"
    text += duration
    if detached:
        text += "-."
    if token.stop < chord.stop:
        text += "~"
    if unsupported and token.start == chord.start:
        label = "MIDI " + ", ".join(map(str, unsupported))
        text += rf"^\markup \tiny {_quoted(label)}"
    return text


def _music(layout, chair, index, voice, voice_numbers, interval, drum):
    bar = layout.score.bars[index]
    voices = layout.voices(chair, index)
    if voice not in voices and (voices or voice != voice_numbers[0]):
        return [_scaled("s", bar.stop - bar.start)]
    if not voices and not bar.short:
        return [r"\oneVoice", _scaled("R", bar.stop - bar.start)]
    sorted_voices = sorted(voices)
    index_in_measure = sorted_voices.index(voice) if sorted_voices else 0
    if len(voices) > 1:
        style = _VOICE_STYLE[index_in_measure % len(_VOICE_STYLE)]
    else:
        style = "oneVoice"
    items = ["\\" + style]
    for token in bar_tokens(voices.get(voice, ()), bar, pickup=index == 0 and bar.short):
        if token.bracket_start:
            items.append(r"\tuplet 3/2 {")
        source = layout.score.locate(token.chord.start)[0] if token.chord is not None else index
        items.append(_token(token, interval, layout.score.bars[source], index_in_measure > 0, drum))
        if token.bracket_stop:
            items.append("}")
    return items


def _voice(layout, chair, voice, voices, interval, runs, clefs):
    drum = chair is not None and chair.section == PERC
    context = "DrumVoice" if drum else "Voice"
    mode = r"\drummode " if drum else ""
    name = f"{part_id(chair)}-V{voice}"
    before = key = None
    lines = []
    for i, bar in enumerate(layout.score.bars):
        if before is not None and i < before:
            continue
        row = []
        if voice == voices[0] and not drum:
            if i in clefs:
                row.append(rf'\clef "{clefs[i]}"')
            written_key = interval.signature(bar.fifths)[0], bar.mode
            if key != written_key:
                row.append(_key(*written_key))
                key = written_key
        if i in runs:
            count = runs[i]
            ticks = (bar.stop - bar.start) * count
            if voice == voices[0]:
                row.extend((r"\oneVoice", _scaled("R", ticks)))
            else:
                row.append(_scaled("s", ticks))
            before = i + count
        else:
            row.extend(_music(layout, chair, i, voice, voices, interval, drum))
        lines.append(" ".join(row) + f" % bar {layout.number(i)}")
    return (
        "\\new "
        + context
        + f' = "{name}" '
        + mode
        + "{\n      "
        + "\n      ".join(lines)
        + "\n    }"
    )


def _staff(layout, chair, interval, solo, runs, expression):
    drum = chair is not None and chair.section == PERC
    context = "DrumStaff" if drum else "Staff"
    labels = ""
    if not solo:
        labels = (
            f"instrumentName = \\markup \\small {_quoted(part_name(chair))}\n"
            f"    shortInstrumentName = \\markup \\small {_quoted(short_name(chair))}"
        )
    voices = sorted(
        {voice for i in layout.occupied.get(chair, ()) for voice in layout.voices(chair, i)}
    ) or [1]
    clefs = clef_changes(layout, chair, interval)
    body = "\n    ".join(
        _voice(layout, chair, voice, voices, interval, runs, clefs) for voice in voices
    )
    if expression:
        body += "\n    " + lily_voice(part_id(chair), layout.score.bars[-1].stop, expression)
    return (
        rf'\new {context} = "{part_id(chair)}" \with {{'
        + "\n    "
        + labels
        + "\n  } <<\n    "
        + body
        + "\n  >>"
    )


def _timing(layout, tempos, marks, runs):
    previous_meter = None
    music = [r"\numericTimeSignature"]
    before = 0
    for i, bar in enumerate(layout.score.bars):
        if i < before:
            continue
        if previous_meter != bar.meter:
            music.append(rf"\time {bar.numerator}/{bar.denominator}")
            previous_meter = bar.meter
            if bar.denominator in (8, 16):
                if bar.numerator == 5:
                    music.append(r"\set Timing.beatStructure = #'(3 2)")
                elif bar.numerator == 7:
                    music.append(r"\set Timing.beatStructure = #'(2 2 3)")
        if i == 0 and bar.short:
            music.append(rf"\partial {_scaled('', bar.stop - bar.start)}")
        elif bar.short:
            music.append(
                rf"\set Timing.measureLength = #(ly:make-moment {bar.stop - bar.start} {WHOLE})"
            )
        if i in tempos:
            music.append(rf"\tempo 4 = {tempos[i]}")
        if i in marks:
            music.append(rf"\mark \markup \box {_quoted(marks[i])}")
        count = runs.get(i, 1)
        music.append(_scaled("s", (bar.stop - bar.start) * count) + " |")
        before = i + count
    music.append(r'\bar "|."')
    return "\n    ".join(music)


def descriptor(chair, transpositions):
    if chair is None:
        return "Conductor’s score · Concert pitch"
    interval = transposition(chair, True, transpositions)
    return " ".join(filter(None, (chair.label, interval.label)))


def pdf_subject(chair, transpositions):
    return (
        f"{descriptor(chair, transpositions)} [{part_id(chair)}]"
        if chair
        else descriptor(None, None)
    )


def source(
    layout,
    *,
    title,
    subtitle,
    composer,
    chair=None,
    transpositions=None,
    rehearsal_interval=16,
    condense=True,
    prefer_turns=True,
    expression=None,
    score_paper="a3",
):
    """Create one complete LilyPond file including notes, layout, and running heads."""
    solo = chair is not None
    compact = not solo and score_paper == "a4"
    chairs = (chair,) if solo else layout.chairs
    annotations = expression_events(layout.score, expression)
    annotated = any(part_id(chair) in annotations for chair in chairs)
    commands = lily_commands() if annotated else ""
    tempos = visible_tempos(layout.score)
    marks = rehearsal_marks(layout, rehearsal_interval)
    runs = rest_runs(layout, chair, set(marks) | set(tempos)) if solo else {}
    groups = []
    for _, family in groupby(chairs, key=lambda member: member.part.family if member else ""):
        staves = [
            _staff(
                layout,
                member,
                transposition(member, solo, transpositions),
                solo,
                runs,
                annotations.get(part_id(member), ()),
            )
            for member in family
        ]
        if len(staves) == 1:
            groups.extend(staves)
        else:
            groups.append("\\new StaffGroup <<\n  " + "\n  ".join(staves) + "\n>>")
    score_body = "\n   ".join(groups)
    if solo:
        score_body = r"\compressMMRests " + score_body
    role = descriptor(chair, transpositions)
    running_title = title[:43] + "…" if len(title) > 44 else title
    running_role = role[:33] + "…" if len(role) > 34 else role
    header_subtitle = rf"subtitle = \markup {{ {_quoted(subtitle)} }}" if subtitle else ""
    header_composer = rf"composer = {_quoted(composer)}" if composer else ""
    editorial = (
        '\n  subsubtitle = \\markup \\small \\italic "Editorial dynamics and hairpins"'
        if annotated
        else ""
    )
    remove = r"\RemoveEmptyStaves" if not solo and condense else ""
    page_turns = prefer_turns and solo and runs and len(layout.score.bars) >= 60
    page_breaker = "page-breaking = #ly:page-turn-breaking" if page_turns else ""
    turn_engraver = r"\consists Page_turn_engraver" if page_turns else ""
    rehearsal_font = -1 if solo else 0
    if compact:
        size = max(10.5, min(19, 19 * (3 / len(chairs)) ** 0.22))
    else:
        size = 20 if solo else max(10.5, min(18, 19.5 * (18 / len(chairs)) ** 0.45))
    return rf'''\version "2.25.12"
\language "nederlands"

{commands}#(set-global-staff-size {size:.2f})
#(set-default-paper-size "{"a4" if solo else score_paper}")

\paper {{
  {page_breaker}
  top-margin = {14 if solo else 16}\mm
  bottom-margin = {15 if solo else 17}\mm
  left-margin = {16 if solo else 18}\mm
  right-margin = {16 if solo else 17}\mm
  indent = {0 if solo else 26}\mm
  short-indent = {0 if solo else 14}\mm
  print-first-page-number = ##f
  print-page-number = ##t
  ragged-bottom = ##f
  ragged-last-bottom = ##t
  markup-system-spacing.basic-distance = #{9 if solo else 12}
  system-system-spacing.basic-distance = #{18 if solo else 19 if compact else 16}
  system-system-spacing.minimum-distance = #{12 if solo else 11}
  system-system-spacing.padding = #{4 if solo else 3}
  oddHeaderMarkup = \markup \unless \on-first-page \fill-line {{
    \smallCaps \tiny {_quoted(running_title)}
    \line {{ \small {_quoted(running_role)} \hspace #1.5 \small \fromproperty #'page:page-number-string }}
  }}
  evenHeaderMarkup = \markup \unless \on-first-page \fill-line {{
    \line {{ \small \fromproperty #'page:page-number-string \hspace #1.5 \small {_quoted(running_role)} }}
    \smallCaps \tiny {_quoted(running_title)}
  }}
  oddFooterMarkup = ##f
  evenFooterMarkup = ##f
}}

\header {{
  title = \markup {{ \fontsize #3 \bold {_quoted(title)} }}
  {header_subtitle}{editorial}
  instrument = \markup {{ \smallCaps {_quoted(role)} }}
  {header_composer}
  pdfsubject = {_quoted(pdf_subject(chair, transpositions))}
  tagline = ##f
}}

\score {{
  <<
   \new Devnull {{
    {_timing(layout, tempos, marks, runs)}
   }}
   {score_body}
  >>
  \layout {{
    \context {{ \Staff {remove} {turn_engraver} \override MultiMeasureRest.expand-limit = #1 }}
    \context {{ \DrumStaff {remove} {turn_engraver} \override MultiMeasureRest.expand-limit = #1 }}
    \context {{
      \Score
      \override BarNumber.break-visibility = ##(#f #f #t)
      \override BarNumber.font-size = #-1
      \override BarNumber.padding = #1.2
      \override MetronomeMark.font-size = #-1
      \override MetronomeMark.padding = #2.5
      \override RehearsalMark.self-alignment-X = #LEFT
      \override RehearsalMark.font-size = #{rehearsal_font}
      \override RehearsalMark.padding = #2.5
      \override SpacingSpanner.common-shortest-duration = #(ly:make-moment 1/8)
    }}
  }}
}}
'''


def write_source(path, text):
    path = Path(path)
    with output_file(path) as temporary:
        temporary.write_text(text, encoding="utf-8")
    return path


def engrave_file(path, timeout=600):
    """Run one single-process engraver and keep a diagnostic log."""
    import lilypond

    path = Path(path)
    log_path = path.with_suffix(".log")
    pdf_path = path.with_suffix(".pdf")
    pdf_path.unlink(missing_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        try:
            proc = subprocess.run(
                [
                    lilypond.executable(),
                    "-dno-point-and-click",
                    "-djob-count=1",
                    "--pdf",
                    "-o",
                    path.stem,
                    path.name,
                ],
                check=False,
                cwd=path.parent,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                env={**os.environ, "LC_ALL": "C.UTF-8"},
            )
        except subprocess.TimeoutExpired as err:
            raise RuntimeError(f"LilyPond exceeded {timeout} seconds. See {log_path}") from err
    diagnostics = log_path.read_text(encoding="utf-8")
    errors = re.findall(
        r"^.*(?:\berror:|barcheck failed|unterminated tie|cannot find start of tie).*$",
        diagnostics,
        re.MULTILINE | re.IGNORECASE,
    )
    if proc.returncode or not pdf_path.is_file() or errors:
        detail = f" {' '.join(errors[:3])}" if errors else f" {diagnostics[-500:].strip()}"
        raise RuntimeError(f"LilyPond failed for {path.name}.{detail} See {log_path}")
    warnings = re.findall(r"^.*\bwarning:.*$", diagnostics, re.MULTILINE | re.IGNORECASE)
    return pdf_path, warnings
