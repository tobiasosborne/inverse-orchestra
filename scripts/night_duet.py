"""An original violin and piano reduction of Night Ferry, using the wind score only."""

import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mido
import numpy as np
from lxml import etree

from edition.check import schema
from experiments.duet.concert import NAMES
from experiments.duet.pulse import Reading
from experiments.duet.score import Draft
from experiments.duet.write import count_events, ledger, write
from experiments.perform import read_midi
from orchestra.evidence import Event
from orchestra.notation import Chord

from .duet_publish import print_score

DEST = Path("outputs/duet/night-ferry")
# Chairs from the octet pass the solo across its existing formal sections.
MELODY = (
    [(1, 0)] * 8
    + [(4, 0)] * 2
    + [(1, 0)]
    + [(4, 12)] * 5
    + [(0, 0)] * 2
    + [(1, 12)] * 4
    + [(1, 0)] * 2
)


def reduce_score(midi_file):
    octet, step = read_midi(midi_file)
    result = []
    for e in octet:
        bar = int(e.beat // 3)
        solo, octave = MELODY[bar]
        if e.part == solo:
            result.append((0, e.beat, e.beat + e.length, e.pitch + octave, e.velocity + 4))
        elif e.part in (2, 6):
            right = e.part == 2
            k = 1 if right else 2
            v = 63 if right else 60
            result.append((k, e.beat, e.beat + e.length, e.pitch, v))
            if (e.beat * 2) % 3 == 0:
                # Take a sustained middle voice into the right hand, staying
                # inside a comfortable octave. Reinforce the low bass on arrivals.
                if right:
                    harmony = [
                        g
                        for g in octet
                        if g.part in (3, 5) and g.beat <= e.beat < g.beat + g.length
                    ]
                    for g in harmony:
                        if 3 <= abs(g.pitch - e.pitch) <= 10 and 55 <= g.pitch <= 76:
                            result.append((1, e.beat, e.beat + e.length, g.pitch, 50))
                            break
                elif (
                    e.beat % 3 == 0
                    and e.pitch >= 43
                    and (bar in (4, 8, 12, 16, 18, 19, 20, 21, 22))
                ):
                    result.append((2, e.beat, e.beat + e.length, e.pitch - 12, 54))
            if bar == 23:
                result[-1] = (*result[-1][:4], 48)
    return sorted(result), step


def notation(rows, step):
    bars = np.arange(25) * 36
    beats = np.arange(49) * 1.5 * step
    parts = []
    for part in range(3):
        notes = {}
        for k, a, b, p, _ in rows:
            if k != part:
                continue
            notes.setdefault((a, b), []).append(
                Event(a * step, b * step, p, 8 if not k else 0, 1.0, 1.0)
            )
        parts.append(
            [
                Chord(round(a * 12), round(b * 12), tuple(batch))
                for (a, b), batch in sorted(notes.items())
            ]
        )
    return Draft(Reading(beats, (6, 8), 0, 2), beats, bars, parts, set(), 1, "minor", 0)


def midi(path, rows, step):
    f = mido.MidiFile(ticks_per_beat=480)
    for i, name in enumerate(NAMES):
        track = f.add_track(name)
        if i == 0:
            track.append(mido.MetaMessage("set_tempo", tempo=round(step * 1e6)))
            track.append(mido.MetaMessage("key_signature", key="Em"))
            track.append(mido.MetaMessage("time_signature", numerator=6, denominator=8))
        track.append(mido.Message("program_change", program=40 if i == 0 else 0, channel=i))
        actions = []
        for k, a, b, p, v in rows:
            if i == k:
                actions.extend([(round(a * 480), 1, p, v), (round(b * 480), 0, p, 0)])
        last = 0
        for t, on, p, v in sorted(actions):
            track.append(
                mido.Message(
                    "note_on" if on else "note_off", note=p, velocity=v, time=t - last, channel=i
                )
            )
            last = t
    f.save(path)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rows, step = reduce_score(Path("outputs/octet/night-ferry.mid"))
    midi(DEST / "night-ferry.mid", rows, step)
    draft = notation(rows, step)
    xml = DEST / "score.musicxml"
    write(draft, xml)
    tree = ET.parse(xml)
    tree.find("work/work-title").text = "Night Ferry"
    tree.find(
        "identification/rights"
    ).text = "Original arrangement for violin and piano · Inverse Orchestra"
    tree.write(xml, encoding="utf-8", xml_declaration=True)
    schema().assertValid(etree.parse(str(xml)))
    if Counter(ledger(draft)) != count_events(xml):
        raise ValueError("Arrangement changed")
    print(len(rows), print_score(draft, DEST, "Night Ferry", original=True))


if __name__ == "__main__":
    main()
