"""Night Ferry, an original concert-pitch miniature for testing an unseen score."""

import re
import subprocess
from pathlib import Path

import mido

from experiments.wind import PARTS

# Absolute pitches. Unmarked c is C4 above the bass group and C3 below.
# Four phrases of six bars. Dynamics are attached to the sounding voice.
LINES = (
    r"""
    R2. | r4. g4\pp( fis8) | e4( fis8 a4 g8) | fis4. r4. |
    R2. | r4. g8\p( a8 b8) |
    d'4( b8 a4 g8) | fis4. r4. | e4\mp( a8 b8 c'8 b8) | a4( fis8 dis4 fis8) |
    g4. b4( g8) | fis4. r4. |
    b4\mf( a8 g8 a8 b8) | d'4( a8 fis4 d8) | e4( fis8 g4 b8) | c'4.\>( b4 g8\!) |
    a4\p( b8 c'4 a8) | b4( fis8 dis4 fis8) |
    g8\mp( a8 b8 c'4 b8) | a4( b8 c'4 a8) | d'4\f( b8 g8 a8 b8) | c'4( b8 a4 g8) |
    fis4.\>( dis4 fis8\!) | e2.\pp\fermata
    """,
    r"""
    r4. r8 b8\p( a8 | g4 e8 d4 e8) | c4( e8 fis4 a8) | fis4.\>( dis4\!) r8 |
    g4\mp( b8 d'4 b8) | c'4( g8 e4 g8) |
    b4( d'8 b8 a8 g8) | a4. fis4 r8 | r8 e8\p( g8 b4 a8) | fis4. dis4( fis8) |
    e4\<( g8 b8 d'8 b8\!) | a4( fis8 dis4) r8 |
    d4.\p g4( d8) | a4. fis4. | g4( b8 e'4 d'8) | c'4. r4. |
    r4. e8\mp( fis8 g8) | fis4( dis8 b,4) r8 |
    e4\<( g8 b4 g8) | fis4( a8 c'4\! a8) | b4\f( g8 d4 g8) | e4.\>( e4 c8) |
    dis4( fis8 a4 fis8\!) | gis2.\pp\fermata
    """,
    r"""
    e8\pp( g8 b8) e8( g8 b8) | c8( e8 g8) c8( e8 g8) | c8( e8 a8) d8( fis8 a8) | b,8( e8 fis8) b,8( dis8 fis8) |
    e8\p( g8 b8) g4( fis8) | e8( g8 c'8) g4( e8) |
    d8( g8 b8) g8( d8 b,8) | d8( fis8 a8) fis4( d8) | c4( e8 g4 e8) | b,8( dis8 fis8) a4( fis8) |
    g4. r8 fis8( e8 | dis4. b,4) r8 |
    r8 d8\mp( g8) r8 d8( g8) | r8 d8( fis8) r8 d8( fis8) | r8 e8( g8) r8 e8( g8) | e4. d4( e8) |
    c8\p( e8 a8) g8( e8 c8) | b,8( dis8 fis8) a8( fis8 dis8) |
    c8\<( e8 g8) b8( g8 e8) | d8( fis8 a8) c'8( a8 fis8\!) | g4.\mf d4( g8) | c4( e8 g4 e8) |
    b,4.\>( dis4 b,8\!) | e2.\pp\fermata
    """,
    r"""
    R2. | R2. | r4. d4.\pp | dis4. r4. |
    b,4.\p e4. | e4. r4. |
    g4( b8 d'4 b8) | a4( fis8 d4) r8 | e4. g4. | fis4. r4. |
    b,4\mp( e8 g4 fis8) | fis4. r4. |
    g4.\mf( b4 g8) | fis4( d8 a,4 d8) | b,4( e8 g4 fis8) | e4. r4. |
    e4\mp( g8 a4 g8) | fis4. r4. |
    g4( e8 c4 e8) | d4\<( fis8 a4 c'8\!) | b4\mf( a8 g4 d8) | g4.\>( c4 e8) |
    fis4. a4.\! | b,2.\pp\fermata
    """,
    r"""
    R2. | R2. | R2. | r4. b,4\pp( dis8) |
    e4. r4. | R2. |
    R2. | r4. a,4\p( d8) | e4( g8 c'4 b8) | a4( fis8 dis4) r8 |
    R2. | r4. r8 d8\mp( fis8 |
    g4 b8 d'4 b8) | a4( fis8 d4 fis8) | g4( b8 d'8 b8 g8) | e4.\>( d4 c8\!) |
    c4.\p r4. | r4. b,4( dis8) |
    e4\<( g8 c'4 b8) | a4( fis8 d4 fis8\!) | g4.\f b4( g8) | e4.\>( c4 e8) |
    fis4( dis8 b,4.\!) | e2.\pp\fermata
    """,
    r"""
    R2. | r4. g4.\pp | a4. a4. | fis4. r4. |
    g4.\p b4. | g4. e4( g8) |
    g4. r4. | a4. d'4. | a4. c'4. | b4. a4. |
    g4. b4. | fis4. r4. |
    b4\mp( d'8 g4 b8) | a4. fis4. | g4. b4. | g4. r4. |
    a4. e4( a8) | dis4( fis8 b4 a8) |
    g4.\<( e4 g8) | a4. fis4.\! | b4.\mf g4. | g4.\>( a4 e8) |
    fis4. dis4.\! | gis2.\pp\fermata
    """,
    r"""
    e,4.\p b,4( e8) | c4. g,4( c8) | a,4. d4. | b,4. fis,4 r8 |
    e,4( b,8 e4 b,8) | c4( g,8 c4 e8) |
    b,4. d4. | a,4. fis,4( a,8) | a,4( e8 a4 e8) | b,4. fis,4 r8 |
    e,4( b,8 e4 b,8) | b,4. r4. |
    g,4\mp( b,8 d4 b,8) | fis,4( a,8 d4 a,8) | e,4( g,8 b,4 e8) | c4. g,4 r8 |
    a,4\p( c8 e4 c8) | b,4. fis,4. |
    c4\<( e8 g4 e8) | d4( fis8 a4 fis8\!) | g,4\mf( b,8 d4 g8) | c4.\>( a,4 c8) |
    b,4. fis,4.\! | e,2.\pp\fermata
    """,
    r"""
    R2. | R2. | R2. | b,4.\pp r4. |
    e,4.\p r4. | c4. r4. |
    b,4. r4. | a,4. r4. | a,4. e4. | b,4. r4. |
    e,4. r4. | b,4. r4. |
    g,4.\mp r4. | fis,4. r4. | e,4. r4. | c4. r4. |
    a,4. e4. | b,4. r4. |
    c4.\<( g,4 c8) | d4.( a,4 d8\!) | g,4.\mf d4. | c4.\>( a,4.) |
    b,4. b,4.\! | e,2.\pp\fermata
    """,
)

CLEFS = ("treble",) * 5 + ("bass",) * 3
ABBR = ("Fl.", "Ob.", "Cl.", "A. sax.", "Flgh.", "B. sax.", "B. cl.", "Tbn.")
GM = (73, 68, 71, 65, 56, 67, 71, 57)
DYN = {"pp": 48, "p": 58, "mp": 69, "mf": 80, "f": 92}
MARKS = {0: "A", 4: "B", 12: "C", 18: "D"}
TITLE = "Night Ferry"


def notation():
    """Build the playable event ledger and LilyPond staves from the same notation."""
    staves = []
    events = []
    for i, (name, line) in enumerate(zip(PARTS, LINES, strict=True)):
        bars = line.strip().split("|")
        if len(bars) != 24:
            raise ValueError(f"{name} has {len(bars)} measures")
        staff = []
        velocity = DYN["p"]
        for j, bar in enumerate(bars):
            offset = 0
            for token in bar.split():
                match = re.match(r"^([a-grR])(is|es)?([',]*)(4\.|8|4|2\.)", token)
                if match is None:
                    raise ValueError(token)
                step, sign, octave, value = match.groups()
                length = {"8": 1, "4": 2, "4.": 3, "2.": 6}[value]
                if step not in ("r", "R"):
                    dynamic = re.search(r"\\(pp|mp|mf|p|f)\b", token)
                    if dynamic:
                        velocity = DYN[dynamic[1]]
                    pitch = (
                        (72 if i == 0 else 60 if i < 5 else 48)
                        + "c d ef g a b".index(step)
                        + 12 * (octave.count("'") - octave.count(","))
                    )
                    pitch += {None: 0, "is": 1, "es": -1}[sign]
                    events.append((i, j * 6 + offset, length, pitch, velocity))
                offset += length
            if offset != 6:
                raise ValueError(f"{name}, bar {j + 1} has {offset} eighths")
            if i == 0 and j in MARKS:
                staff.append(r'\mark \markup \box "' + MARKS[j] + '"')
            if i == 0 and j == 22:
                staff.append(r'\mark \markup \italic "rit."')
            staff.append(bar.strip() + " |")
            if (j + 1) % 6 == 0 and j != 23:
                staff.append(r"\pageBreak" if j == 11 else r"\break")
        tempo = r'\tempo "Andante, with a lilt" 4. = 68' if i == 0 else ""
        anchor = "c''" if i == 0 else "c'" if i < 5 else "c"
        content = "\n".join(staff)
        staves.append(rf'''\new Staff \with {{ instrumentName = "{name}" shortInstrumentName = "{ABBR[i]}" }}
        \fixed {anchor} {{ \clef {CLEFS[i]} \key e \minor \time 6/8 {tempo}
        {content} \bar "|." }}''')
    return events, staves


def midi(events, path):
    score = mido.MidiFile(ticks_per_beat=480)
    for i, name in enumerate(PARTS):
        track = score.add_track(name)
        if i == 0:
            track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(102)))
            track.append(mido.MetaMessage("time_signature", numerator=6, denominator=8))
            track.append(mido.MetaMessage("key_signature", key="Em"))
        track.append(mido.Message("program_change", channel=i, program=GM[i]))
        t = 0
        for part, start, duration, p, v in events:
            if part != i:
                continue
            track.append(
                mido.Message("note_on", channel=i, note=p, velocity=v, time=240 * (start - t))
            )
            track.append(mido.Message("note_off", channel=i, note=p, time=240 * duration))
            t = start + duration
        track.append(mido.MetaMessage("end_of_track", time=240 * (144 - t)))
    score.save(path)


def validate_midi(path, events):
    """Check the engraver's independent MIDI as well as the performance input."""
    file = mido.MidiFile(path)
    rows = []
    for track in file.tracks:
        now = 0
        start = None
        notes = []
        for msg in track:
            now += msg.time
            if msg.type == "note_on" and msg.velocity:
                if start is not None:
                    raise ValueError("Overlapping parts")
                start = now
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if start is None:
                    raise ValueError("Unexpected release")
                notes.append(
                    (
                        start * 2 / file.ticks_per_beat,
                        (now - start) * 2 / file.ticks_per_beat,
                        msg.note,
                    )
                )
                start = None
        if start is not None:
            raise ValueError("Missing release")
        if notes:
            rows.append(notes)
    expected = [[tuple(e[1:4]) for e in events if e[0] == i] for i in range(len(PARTS))]
    if rows != expected:
        raise ValueError(f"{path} differs from concert-pitch ledger")


def engrave(out):
    import lilypond

    events, staves = notation()
    out.mkdir(parents=True, exist_ok=True)
    source = (
        r"""\version "2.25.12"
#(set-global-staff-size 13.5)
\paper {
  #(set-paper-size "a4")
  page-count = 2
  top-margin = 13\mm bottom-margin = 13\mm left-margin = 15\mm right-margin = 15\mm
  ragged-last-bottom = ##f
  system-system-spacing.basic-distance = #19
  oddFooterMarkup = \markup \fill-line { \small "INVERSE ORCHESTRA     /     WIND OCTET" \small \fromproperty #'page:page-number-string }
  evenFooterMarkup = \oddFooterMarkup
  oddHeaderMarkup = ##f evenHeaderMarkup = ##f
}
\header {
  title = "Night Ferry"
  subtitle = "for wind octet"
  composer = "Inverse Orchestra   ·   Study No. 1"
  instrument = "Concert pitch"
  tagline = ##f
}
\score { \new StaffGroup <<
"""
        + "\n".join(staves)
        + r"""
>> \layout { indent = 25\mm short-indent = 14\mm ragged-last = ##f } \midi { } }
"""
    )
    (out / "night-ferry.ly").write_text(source)
    subprocess.run(
        [lilypond.executable(), "--loglevel=WARNING", "night-ferry.ly"], cwd=out, check=True
    )
    midi(events, out / "night-ferry.mid")
    validate_midi(out / "night-ferry.midi", events)
    validate_midi(out / "night-ferry.mid", events)
    print(len(events), "attacks verified against both MIDI exports")


if __name__ == "__main__":
    engrave(Path("outputs/octet"))
