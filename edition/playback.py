"""One MIDI track per player. Retain the pulse map without changing written ticks."""

import mido
import numpy as np

from orchestra.chorale_parts import CATALOG
from orchestra.pulse import Q

RESOLUTION = 480
MULT = RESOLUTION // Q


def write(ed, path, env):
    mid = mido.MidiFile(type=1, ticks_per_beat=RESOLUTION)

    def track(name, rows):
        tr = mid.add_track(name)
        last = 0
        for tick, _, msg in sorted(rows, key=lambda x: x[:2]):
            msg.time = int(tick - last)
            tr.append(msg)
            last = tick
        tr.append(mido.MetaMessage("end_of_track", time=int(ed.bars[-1] * MULT - last)))

    rows = []
    for i, dt in enumerate(np.diff(ed.score.grid.times)):
        if dt <= 0 or dt > 16:
            raise ValueError("Invalid tempo map")
        rows.append((i * RESOLUTION, 1, mido.MetaMessage("set_tempo", tempo=round(dt * 1e6))))
    for i, (beats, unit) in enumerate(ed.meters):
        if not i or ed.meters[i] != ed.meters[i - 1]:
            rows.append(
                (
                    ed.bars[i] * MULT,
                    0,
                    mido.MetaMessage("time_signature", numerator=beats, denominator=unit),
                )
            )
    keys = (
        ["Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#"]
        if ed.score.mode != "minor"
        else ["Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m"]
    )
    rows.append((0, 0, mido.MetaMessage("key_signature", key=keys[ed.score.key + 6])))
    track(ed.work.title.replace("’", chr(39)).encode("latin-1", "replace").decode("latin-1"), rows)
    median = np.median(env[env > np.max(env) * 0.12])
    for channel, k in enumerate(ed.parts):

        def message(kind, channel=channel, **kwargs):
            return mido.Message(kind, channel=channel, **kwargs)

        rows = [
            (0, 0, message("program_change", program=CATALOG[k].gm)),
            (
                0,
                0,
                message(
                    "control_change",
                    control=10,
                    value=round(np.linspace(43, 85, len(ed.parts))[channel]),
                ),
            ),
        ]
        for chord in ed.score.parts[k]:
            note = chord.notes[0]
            a, b = round(note.start * 50), round(note.end * 50)
            level = np.median(env[a:b]) if b > a and a < len(env) else median
            velocity = round(np.clip(68 + 26 * np.log(max(0.1, level / median)), 42, 94))
            rows.extend(
                [
                    (
                        chord.a * MULT,
                        2,
                        message("note_on", note=int(note.pitch), velocity=velocity),
                    ),
                    (chord.b * MULT, 1, message("note_off", note=int(note.pitch), velocity=0)),
                ]
            )
        track(CATALOG[k].name, rows)
    mid.save(path)
