"""Engrave violin with piano grand staff from a sealed event list, without reference edits."""

import argparse
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import mido
import numpy as np
from pypdf import PdfReader

from experiments.duet.score import arrange
from experiments.duet.write import CREDIT, ledger, measure, write
from orchestra.engrave import TONICS, compile_file, layer

from .duet_data import CACHE, OUT, dump, rows, sha
from .duet_round import folder
from .duet_score import check

BOOK = OUT.parent / "editions"


def staff(draft, k):
    n, d = draft.reading.meter
    tempo = round(60 * draft.reading.quarters / np.median(np.diff(draft.times)))
    lines = [
        r"\clef bass" if k == 2 else r"\clef treble",
        rf"\time {n}/{d}",
        rf"\key {TONICS[draft.mode][draft.key + 6]} \{draft.mode}",
    ]
    if k == 0:
        lines.append(rf"\tempo 4 = {tempo}")
    if draft.pickup:
        lines.append(rf"\partial 4*{draft.pickup}/12")
    for bar in range(len(draft.bars) - 1):
        seq = list(measure(draft, k, bar))
        if not any(t.chord for t in seq) and not (draft.pickup and bar == 0):
            length = int(draft.bars[bar + 1] - draft.bars[bar])
            text = rf"R1*{length}/48"
        else:
            text = layer(seq, 8 if k == 0 else 0, draft.key, 0, draft.bars[-1])
        lines.append(text + " |")
    lines.append(r'\bar "|."')
    return "\n".join(lines)


def lily(draft, title, *, original=False, external=False):
    heading = (
        "Original arrangement   /   Inverse Orchestra"
        if original
        else "Automatic transcription   /   Review copy"
    )
    footer = (
        "VIOLIN AND PIANO" if original or external else "KRAISLER   ·   Kim et al.   ·   CC BY 4.0"
    )
    return rf'''\version "2.25.12"
% {"" if external else CREDIT}
#(set-global-staff-size 16.4)
\header {{
  title = "{title}"
  subtitle = "Violin and piano"
  composer = "{heading}"
  tagline = ##f
}}
\paper {{
  #(set-paper-size "a4")
  top-margin = 14\mm bottom-margin = 14\mm
  left-margin = 16\mm right-margin = 16\mm
  ragged-last-bottom = ##f
  print-first-page-number = ##t
  oddHeaderMarkup = ##f
  evenHeaderMarkup = ##f
  oddFooterMarkup = \markup \fill-line {{
      \small "INVERSE ORCHESTRA"
      \small "{footer}"
      \fromproperty #'page:page-number-string
  }}
  evenFooterMarkup = \oddFooterMarkup
  system-system-spacing.minimum-distance = #12
  system-system-spacing.padding = #3
}}
\score {{
 <<
  \new Staff \with {{ instrumentName = "Violin" shortInstrumentName = "Vln." }} {{
   {staff(draft, 0)}
  }}
  \new PianoStaff \with {{ instrumentName = "Piano" shortInstrumentName = "Pno." }} <<
   \new Staff {{ {staff(draft, 1)} }}
   \new Staff {{ {staff(draft, 2)} }}
  >>
 >>
 \layout {{
  indent = 17\mm short-indent = 10\mm
  \context {{ \Score
    \override BarNumber.break-visibility = ##(#f #f #t)
    \override BarNumber.font-size = #-1
    \override MetronomeMark.font-size = #-1
    \override SpacingSpanner.common-shortest-duration = #(ly:make-moment 1/8)
  }}
 }}
 \midi {{ }}
}}
'''


def verify_attacks(draft, midi):
    # LilyPond may shorten notes marked staccato. Check attacks independently.
    file = mido.MidiFile(midi)
    actual = Counter()
    for i, track in enumerate(file.tracks[1:]):
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity:
                actual[i, tick * 24 / file.ticks_per_beat, msg.note] += 1
    expected = Counter((k, a, p) for k, a, b, p in ledger(draft))
    if actual != expected:
        raise ValueError(
            f"Printed attacks disagree: {len(expected - actual)} missing, {len(actual - expected)} extra"
        )


def performance(events, env, dest):
    """Use a separate millisecond clock for the unquantized performance."""
    file = mido.MidiFile(ticks_per_beat=500)
    median = max(1e-8, np.quantile(env, 0.60))
    for k, name in enumerate(("Piano", "Violin")):
        track = file.add_track(name)
        if not k:
            track.append(mido.MetaMessage("set_tempo", tempo=500000))
        track.append(mido.Message("program_change", program=(0, 40)[k], channel=k))
        last = {}
        # Cap a same-key release at the next attack to avoid MIDI voice ambiguity.
        actions = []
        for a, b, p, inst in sorted(events.tolist(), reverse=True):
            if inst != k:
                continue
            t = round(a * 1000)
            end = min(last.get(p, 10**9), max(t + 1, round(b * 1000)))
            if end <= t:
                raise ValueError("Overlapping identical MIDI attack")
            sample = int(np.clip(round(a * 50) + 2, 0, len(env) - 1))
            v = int(np.clip(round(67 + 19 * np.log(max(0.1, env[sample] / median))), 32, 110))
            actions.extend([(t, 1, int(p), v), (end, 0, int(p), 0)])
            last[p] = t
        prev = 0
        for t, on, p, velocity in sorted(actions):
            track.append(
                mido.Message(
                    "note_on" if on else "note_off",
                    note=p,
                    velocity=velocity,
                    channel=k,
                    time=t - prev,
                )
            )
            prev = t
    file.save(dest)
    restored = Counter()
    for k, track in enumerate(mido.MidiFile(dest).tracks):
        t = 0
        for msg in track:
            t += msg.time
            if msg.type == "note_on" and msg.velocity:
                restored[k, t, msg.note] += 1
    if restored != Counter((int(k), round(a * 1000), int(p)) for a, b, p, k in events):
        raise ValueError("Performance attack mismatch")


def print_score(draft, dest, title, *, original=False, external=False):
    path = dest / "score.ly"
    path.write_text(lily(draft, title, original=original, external=external))
    pdf = compile_file(path)
    text = path.with_suffix(".log").read_text()
    verify_attacks(draft, path.with_suffix(".midi"))
    pages = PdfReader(pdf).pages
    warnings = [x for x in text.splitlines() if "warning:" in x]
    if "bar check failed" in text or "barcheck failed" in text or not pages:
        raise ValueError("Invalid notation")
    return {"pages": len(pages), "warnings": warnings}


def reprint(item):
    role, r = item
    key = r["sha256"]
    root = folder(role)
    with np.load(root / "predictions" / (key + ".npz")) as f:
        events = f["fusion"]
    with np.load(CACHE / (key + ".npz")) as f:
        d = dict(f)
    draft = arrange(d, events)
    dest = BOOK / role / r["id"] / r["room"]
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "score.musicxml"
    write(draft, file)
    source = root / "notation" / key
    if sha(file) != sha(source / file.name):
        raise ValueError("Notation differs from first prediction")
    shutil.copyfile(source / "playback.mid", dest / "playback.mid")
    performance(events, d["env"], dest / "performance.mid")
    title = "Duet " + r["id"] + "   ·   " + r["room"].capitalize()
    record = print_score(draft, dest, title)
    dump(
        dest / "audit.json",
        record | {"audio": key, "notation": sha(file), "performance": len(events)},
    )
    print(role, r["id"], r["room"], record["pages"], len(record["warnings"]), flush=True)


def panel(role):
    check(role)
    jobs = [(role, r) for r in rows(role)]
    with ProcessPoolExecutor(5) as pool:
        tasks = [pool.submit(reprint, item) for item in jobs]
        errors = [
            (item[1]["id"], item[1]["room"], str(task.exception()))
            for item, task in zip(jobs, tasks, strict=True)
            if task.exception()
        ]
    if errors:
        raise ValueError(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    panel("dev" if parser.parse_args().dev else "test")
