"""The Tern, an original 18-bar miniature in compound duple time."""

from io import BytesIO

import mido

EIGHTH = 240


def example_midi() -> bytes:
    """Return an ordinary format-1 SMF. The player gets only these bytes."""
    score = mido.MidiFile(type=1, ticks_per_beat=2 * EIGHTH)
    clock = score.add_track("The Tern")
    clock.append(mido.MetaMessage("time_signature", numerator=6, denominator=8))
    clock.append(mido.MetaMessage("key_signature", key="Gm"))
    tempos = [62, 66, 67, 61, 68, 72, 71, 63, 76, 80, 78, 71, 66, 65, 60, 55, 52, 43]
    for i, pulse in enumerate(tempos):
        for j, rate in enumerate((pulse, pulse - 2)):
            clock.append(
                mido.MetaMessage(
                    "set_tempo", tempo=round(40_000_000 / rate), time=3 * EIGHTH if i or j else 0
                )
            )
    clock.append(mido.MetaMessage("end_of_track", time=3 * EIGHTH))

    def part(channel, program, name, volume=127):
        track = score.add_track(name)
        track.append(mido.Message("program_change", channel=channel, program=program))
        track.append(mido.Message("control_change", channel=channel, control=7, value=volume))
        position = 0

        def add(t, gate, key, level):
            """Insert a note. With a zero gate, send a CC or (key 0) a new program."""
            nonlocal position
            tick = round(t * EIGHTH)
            address = {"channel": channel, "time": tick - position}
            if gate:
                track.append(mido.Message("note_on", **address, note=key, velocity=level))
                track.append(
                    mido.Message(
                        "note_off", channel=channel, time=round(gate * EIGHTH), note=key, velocity=0
                    )
                )
            elif key:
                track.append(mido.Message("control_change", **address, control=key, value=level))
            else:
                track.append(mido.Message("program_change", **address, program=level))
            position = tick + round(gate * EIGHTH)

        return add

    reed = part(0, 68, "Oboe, then flute")
    harp = part(1, 46, "Harp", 109)
    cello = part(2, 42, "Cellos", 82)
    bow = part(3, 40, "Violins", 110)
    horn = part(4, 60, "Horn", 104)
    reply = part(5, 71, "Clarinet", 108)
    # Melody (pitch, eighths), bass, harp arpeggio, sustained violin and horn.
    bars = [
        ([(0, 2), (74, 1), (79, 2), (81, 1)], 43, [43, 50, 58, 62, 69, 67], 0, 58),
        ([(82, 3), (81, 1), (79, 2)], 39, [39, 46, 55, 62, 67, 70], 62, 55),
        ([(75, 2), (74, 1), (72, 2), (69, 1)], 48, [48, 55, 63, 69, 72, 67], 63, 55),
        ([(67, 2), (66, 2), (62, 1)], 38, [38, 45, 57, 60, 66], 60, 57),
        ([(74, 1), (76, 1), (77, 1), (79, 2), (81, 1)], 46, [46, 50, 55, 62, 67, 74], 62, 55),
        ([(84, 3), (82, 2), (81, 1)], 45, [45, 48, 53, 60, 65, 69], 65, 60),
        ([(82, 2), (81, 1), (79, 1), (77, 1), (74, 1)], 43, [43, 50, 58, 62, 70, 74], 67, 58),
        ([(76, 3), (74, 2)], 38, [38, 45, 54, 60, 64], 66, 57),
        ([(86, 3), (82, 2), (79, 1)], 39, [39, 46, 55, 62, 67, 70], 67, 58),
        ([(77, 1), (81, 1), (82, 1), (86, 2), (89, 1)], 38, [38, 46, 53, 62, 70, 74], 70, 53),
        ([(87, 3), (86, 2), (84, 1)], 48, [48, 55, 63, 67, 74, 79], 74, 63),
        ([(81, 2), (78, 1), (74, 2)], 38, [38, 45, 54, 60, 66, 69], 72, 57),
        ([(0, 2), (74, 1), (79, 2), (81, 1)], 43, [43, 50, 58, 62, 69, 67], 70, 55),
        ([(82, 2), (86, 1), (81, 1), (79, 2)], 39, [39, 46, 55, 62, 67, 70], 67, 58),
        ([(75, 2), (74, 1), (72, 2), (69, 1)], 48, [48, 55, 63, 69, 72, 67], 63, 55),
        ([(67, 2), (66, 1), (69, 1), (74, 2)], 38, [38, 45, 57, 60, 66], 60, 57),
        ([(72, 1), (70, 1), (69, 2), (67, 2)], 43, [43, 50, 58, 62, 69], 58, 50),
        ([(67, 5)], 43, [43, 50, 59, 64, 69, 74], 59, 50),
    ]
    contour = [62, 69, 66, 59, 72, 77, 74, 62, 78, 82, 84, 76, 71, 68, 61, 57, 53, 47]
    for i, (melody, bass, plucks, top, middle) in enumerate(bars):
        t = 6 * i
        v = contour[i]
        if i == 8:
            reed(t, 0, 0, 73)
        at = t
        for key, width in melody:
            if key:
                reed(at, width, key, v + (3 if width >= 2 else -3))
            at += width
        for j, key in enumerate(plucks):
            harp(
                t + (0.50 if i == 17 else 1) * j,
                1.0 if i != 17 else 0.50,
                key,
                v - (4, 13, 9, 6, 12, 16)[j],
            )
        cello(t, 5.8 if i != 17 else 5.2, bass, v - 11)
        horn(t + 0.04, 5.3, middle, v - 12)
        if top:
            bow(t, 0, 11, min(127, v + 28))
            bow(t, 6 if i < 17 else 5, top, v - 9)

    for t, key, gate in [
        (20, 62, 1),
        (21, 66, 2),
        (23, 69, 1),
        (24, 70, 3),
        (27, 67, 3),
        (30, 65, 4),
        (45, 62, 1),
        (46, 67, 2),
        (48, 70, 3),
        (51, 69, 1),
        (52, 67, 2),
        (54, 65, 3),
        (57, 62, 3),
        (60, 63, 3),
        (63, 67, 2),
        (65, 69, 1),
        (66, 66, 3),
        (69, 62, 2),
        (91, 57, 1),
        (92, 60, 1),
        (93, 62, 3),
        (96, 58, 3),
        (99, 57, 3),
        (102, 55, 5),
    ]:
        reply(t, gate, key, 66 if t < 90 else 47)
    data = BytesIO()
    score.save(file=data)
    return data.getvalue()
