"""Transcribe a string quartet clip or engrave the sealed test panel."""

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import mido
import numpy as np
from lxml import etree
from pypdf import PdfReader, PdfWriter

from edition import playback, press, xml
from edition.check import read
from edition.notation import CONCERT, TONICS, clef
from experiments.quartet.export import QuartetEdition, export, validator
from orchestra.chorale_parts import CATALOG
from orchestra.engrave import compile_file
from strings.transcribe import CREDIT

from .quartet_data import CACHE, FEATURES, OUT, audio, digest, dump, items
from .quartet_round import PRIMARY, verify

DEST = OUT.parent / "editions"


@lru_cache(maxsize=1)
def model():
    file = CACHE / "final.joblib"
    if digest(file) != json.loads(file.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Changed local model")
    return joblib.load(file)


def decode(wav):
    key = digest(wav)
    f = FEATURES / (key + ".npz")
    if not f.exists():
        from orchestra.listen import Listener

        Listener().extract(wav, f)
    with np.load(f) as z:
        if str(z["sha256"]) != key:
            raise ValueError("Feature mismatch")
        d = dict(z)
    edge = None
    first = float(d["meta"][d["repair"] > 0, 0].min())
    if first >= 0.25 and d["env"][: round(first * 50)].mean() >= 0.1 * np.median(d["env"]):
        from strings.audio import Spectra
        from strings.revisit import pickup_context

        context = FEATURES / (key + "-edge.npz")
        if not context.exists():
            pickup_context(d, Spectra(wav, d["tuning"][0]), FEATURES, key)
        with np.load(context) as z:
            if str(z["sha256"]) != key:
                raise ValueError("Edge mismatch")
            edge = dict(z)
    path = model().original.rank(d)[0][0]
    score, ledger = model().decode(d, path, edge)
    return QuartetEdition(score, path, d["env"]), ledger, d["env"]


def music(ed, part, solo):
    name = CATALOG[part].name
    label = (
        "" if solo else rf'instrumentName = "{name}" shortInstrumentName = "{CATALOG[part].short}"'
    )
    # The source expression heuristic can terminate a hairpin on a rest.
    # Limit the print view to spans with both endpoints on sounding tokens.
    sounding = [t.start for i in range(ed.size) for t in ed.notes[part, i] if t.chord]
    spans = {}
    begin = None
    for t, mark in sorted((float(k), v) for k, v in ed.info["hairpins"].get(str(part), {}).items()):
        if mark == "crescendo":
            begin = t
        elif begin is not None and begin in sounding and t in sounding and t > begin:
            spans[begin] = "crescendo"
            spans[t] = "stop"
            begin = None
    words = [
        rf'\new Staff \with {{ {label} }} {{ \clef "{clef(part, False)}"',
        rf"\key {TONICS[ed.score.mode][ed.score.key + 6]} \{ed.score.mode}",
        rf"\numericTimeSignature \time {ed.meters[0][0]}/{ed.meters[0][1]}",
    ]
    if solo or part == ed.parts[0]:
        words.append(rf"\tempo 4 = {ed.tempo}")
    breaks = ed.part_breaks if solo else ed.breaks
    for bar in range(ed.size):
        tokens = ed.notes[part, bar]
        for tok in tokens:
            if tok.tuplet and tok.start % 12 == 0:
                words.append(r"\tuplet 3/2 {")
            note = "R" if len(tokens) == 1 else "r"
            if tok.chord:
                step, alter, octave = ed.pitch(tok.chord, CONCERT)
                note = (
                    step + "is" * alter + "es" * (-alter) + "'" * (octave - 3) + "," * (3 - octave)
                )
            note += str(tok.denom) + "." * tok.dot
            dynamic = ed.info["expression"].get(str(part), {}).get(str(tok.start))
            _, curve, short = ed.gestures(part, tok)
            hair = spans.get(tok.start)
            if short and not tok.tie_in:
                note += "-."
            if curve:
                note += "(" if curve == "start" else ")"
            if dynamic and tok.chord:
                note += chr(92) + dynamic
            if hair == "crescendo":
                note += r"\<"
            if hair == "stop" and not dynamic:
                note += r"\!"
            if tok.tie_out:
                note += "~"
            words.append(note)
            if tok.tuplet and (tok.start + tok.duration) % 12 == 0:
                words.append("}")
        if bar + 1 < ed.size:
            words.append(r"| \break" if bar + 1 in breaks else r"| \noBreak")
        else:
            words.append(r'\bar "|."')
    return " ".join(words) + " }"


def lily(ed, solo, scale):
    if solo is not None:
        size = 20.0
        body = music(ed, solo, True)
    else:
        size = min(17.5, 17 * (3 / (1 + len(ed.breaks))) ** 0.54)
        body = "\\new StaffGroup <<\n" + "\n".join(music(ed, k, False) for k in ed.parts) + "\n>>"
    return rf"""\version "2.25.12"
% {CREDIT}
#(set-global-staff-size {size * scale:.2f})
\header {{ tagline = ##f }}
\paper {{
 #(set-paper-size "a4")
 left-margin = 16\mm right-margin = 16\mm
 top-margin = 44\mm bottom-margin = 23\mm
 print-page-number = ##f
 ragged-right = ##f ragged-last-bottom = ##f
 top-system-spacing.basic-distance = #9
 system-system-spacing.minimum-distance = #9
 system-system-spacing.basic-distance = #15
 system-system-spacing.padding = #2
}}
\score {{
 {body}
 \layout {{
  indent = {0 if solo is not None else 21}\mm
  short-indent = {0 if solo is not None else 11}\mm
  \context {{ \Score
   \override BarNumber.break-visibility = ##(#f #f #t)
   \override BarNumber.font-size = #-1
   \override MetronomeMark.font-size = #-1
   \override SpacingSpanner.common-shortest-duration = #(ly:make-moment 1/8)
  }}
 }}
 \midi {{ }}
}}
"""


def verify_midi(path, ledger, solo=None, engraved=False):
    f = mido.MidiFile(path)
    observed = Counter()
    for tr in f.tracks[1:]:
        pending = {}
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity:
                pending[msg.note] = t
            elif msg.type in ("note_off", "note_on"):
                a = pending.pop(msg.note)
                # MIDI from LilyPond may shorten staccato notes. The original
                # MusicXML and tempo-aware playback must preserve full lengths.
                key = (a * 12 / f.ticks_per_beat, msg.note)
                if not engraved:
                    key += (tr.name, t * 12 / f.ticks_per_beat)
                observed[key] += 1
        if pending:
            raise ValueError("Unreleased note")
    wanted = Counter(
        (a, p) if engraved else (a, p, k, b)
        for k, a, b, p, *_ in ledger
        if solo is None or k == CATALOG[solo].name
    )
    if observed != wanted:
        raise ValueError(
            f"{path} differs from ledger: {len(wanted - observed)} missing, {len(observed - wanted)} extra"
        )


def render(ed, folder, stem, ledger, solo=None):
    raw = folder / "Engraving" / (Path(stem).name + ".ly")
    raw.parent.mkdir(exist_ok=True)
    for scale in (1.0, 0.92, 0.84, 0.76, 0.68):
        raw.write_text(lily(ed, solo, scale))
        pdf = compile_file(raw)
        log = raw.with_suffix(".log").read_text()
        if "barcheck failed" in log:
            raise ValueError("Notated duration failed to fill a bar")
        if len(PdfReader(pdf).pages) == 1 and "overfull" not in log and "compressing" not in log:
            break
    else:
        raise ValueError(f"Unresolved overflow in {stem}")
    verify_midi(raw.with_suffix(".midi"), ledger, solo, True)
    dest = folder / (stem + ".pdf")
    press.leaf(ed, pdf, dest, "Automated draft", solo)
    pages = PdfReader(dest).pages
    if len(pages) != 1 or len(pages[0].get_contents().get_data()) < 1500:
        raise ValueError("Empty engraving")
    return [s for s in log.splitlines() if "warning:" in s]


def publish(wav, folder, *, check=None, title=None, make_pdf=True):
    ed, ledger, env = decode(wav)
    path = folder / "Concert-score.musicxml"
    record = export(ed, ledger, path)
    if check and digest(path) != check:
        raise ValueError(f"Replayed engraving changed {digest(wav)}")
    if title:
        from edition.notation import Work

        ed.work = Work(title, "Automatic transcription · Review copy", source=CREDIT)
    concert = read(path)
    (folder / "Parts").mkdir(exist_ok=True)
    playback.write(ed, folder / "Playback.mid", env)
    verify_midi(folder / "Playback.mid", ledger)
    messages = []
    for i, part in enumerate(ed.parts):
        stem = f"Parts/{i + 1}-" + CATALOG[part].name.replace(" ", "-")
        f = folder / (stem + ".musicxml")
        xml.write(ed, f, solo=part)
        validator().assertValid(etree.parse(str(f)))
        name = CATALOG[part].name
        if read(f) != {name: concert[name]}:
            raise ValueError("Part disagrees with score")
        if make_pdf:
            messages.extend(render(ed, folder, stem, ledger, part))
    if make_pdf:
        messages.extend(render(ed, folder, "Concert-score", ledger))
    dump(folder / "decisions.json", record | {"audio": digest(wav), "warnings": messages})
    print(folder, len(ledger), "events", len(messages), "warnings", flush=True)


def label(r):
    name = r["work"].replace("Dvorak", "Dvořák")
    name = re.sub(r"OP(\d+)", r"Op. \1", name)
    name = re.sub(r"NO(\d+)", r" No. \1", name)
    return re.sub(r"K(\d+)", r"K. \1", name)


def panel_member(r):
    folder = DEST / r["id"]
    if (folder / "decisions.json").exists():
        return
    pred = OUT / "predictions" / r["sha256"] / PRIMARY / "score.musicxml"
    publish(audio(r), folder, check=digest(pred), title=label(r) + "  ·  " + r["id"])


def panel():
    verify(False)
    entries = items("test")
    validator()
    press.fonts()
    with ProcessPoolExecutor(7) as workers:
        tasks = [workers.submit(panel_member, r) for r in entries]
        failed = []
        for r, job in zip(entries, tasks, strict=True):
            if job.exception():
                failed.append(r["id"])
                print("Failed", r["id"], job.exception(), flush=True)
        if failed:
            raise RuntimeError(f"Unfinished engravings {failed}")
    book = PdfWriter()
    for r in entries:
        page = PdfReader(DEST / r["id"] / "Concert-score.pdf").pages[0]
        book.add_page(page)
        book.add_outline_item(title=label(r) + "  " + r["id"], page_number=len(book.pages) - 1)
    book.write(DEST / "Quartet-study.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--panel", action="store_true")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    if args.panel:
        panel()
    elif args.audio and args.out:
        publish(args.audio, args.out, make_pdf=not args.no_pdf)
    else:
        parser.error("Provide a WAV and --out, or use --panel")
