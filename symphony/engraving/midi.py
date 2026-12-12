"""Standard MIDI files for written positions or observed performance timing."""

from collections import defaultdict
from heapq import heappush, heapreplace
from pathlib import Path

import mido

from orchestra.parts import PERC
from symphony.score import PPQ

from ._files import output_file
from .tempo import tempos

SCORE_TPQ = 960
PLAYBACK_TPQ = 9600
PLAYBACK_TEMPO = 500_000
TICKS_PER_SECOND = PLAYBACK_TPQ * 1_000_000 // PLAYBACK_TEMPO
MAJOR_KEYS = ("Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#")
MINOR_KEYS = (
    "Abm",
    "Ebm",
    "Bbm",
    "Fm",
    "Cm",
    "Gm",
    "Dm",
    "Am",
    "Em",
    "Bm",
    "F#m",
    "C#m",
    "G#m",
    "D#m",
    "A#m",
)


def _append(track, messages, end):
    last = 0
    for tick, _, message in sorted(messages, key=lambda event: event[:2]):
        if tick - last > 0x0FFFFFFF:
            raise ValueError(f"MIDI delta time {tick - last} exceeds the SMF 28-bit limit")
        track.append(message.copy(time=tick - last))
        last = tick
    if end - last > 0x0FFFFFFF:
        raise ValueError(f"MIDI end time {end - last} exceeds the SMF 28-bit delta limit")
    track.append(mido.MetaMessage("end_of_track", time=end - last))


def _score_map(score):
    scale = SCORE_TPQ // PPQ
    for at, seconds_per_quarter in tempos(score.clock):
        tempo = round(seconds_per_quarter * 1_000_000)
        if not 1 <= tempo <= 0xFFFFFF:
            raise ValueError(f"Clock tempo at written tick {at} exceeds the MIDI tempo range")
        yield at * scale, 0, mido.MetaMessage("set_tempo", tempo=tempo)

    previous_meter = previous_key = None
    for i, bar in enumerate(score.bars):
        tick = bar.start * scale
        if bar.meter != previous_meter:
            if bar.numerator > 255:
                raise ValueError(f"Time signature numerator {bar.numerator} exceeds MIDI range")
            yield (
                tick,
                1,
                mido.MetaMessage(
                    "time_signature", numerator=bar.numerator, denominator=bar.denominator
                ),
            )
            previous_meter = bar.meter
        if (bar.fifths, bar.mode) != previous_key:
            key = (MAJOR_KEYS if bar.mode == "major" else MINOR_KEYS)[bar.fifths + 7]
            yield tick, 2, mido.MetaMessage("key_signature", key=key)
            previous_key = bar.fifths, bar.mode
        if bar.short:
            marker = "Pickup" if i == 0 else "Short final bar"
            yield (
                tick,
                3,
                mido.MetaMessage("marker", text=f"{marker}: {bar.stop - bar.start}/24 quarters"),
            )


def _notes_by_chair(score, playback):
    notes = defaultdict(list)
    for note, attack in score.rows():
        if playback:
            first = round(attack.start * TICKS_PER_SECOND)
            last = max(first + 1, round(attack.end * TICKS_PER_SECOND))
        else:
            scale = SCORE_TPQ // PPQ
            first, last = note.start * scale, note.stop * scale
        notes[attack.chair].append((first, last, attack.pitch, attack.velocity))
    return notes


def _overlap_layers(notes):
    """Keep ambiguous note-offs apart, including repeated pitches during rubato."""
    layer_ends = defaultdict(list)
    layers = []
    for start, stop, pitch, velocity in sorted(notes):
        ends = layer_ends[pitch]
        if ends and ends[0][0] <= start:
            _, layer = ends[0]
            heapreplace(ends, (stop, layer))
        else:
            layer = len(ends)
            heappush(ends, (stop, layer))
        if layer == len(layers):
            layers.append([])
        layers[layer].append((start, stop, pitch, velocity))
    return layers


def _routes(score, notes, playback):
    pitched = drums = 0
    for chair in score.chairs:
        layers = _overlap_layers(notes[chair]) if playback else [notes[chair]]
        for i, layer in enumerate(layers):
            if chair.section == PERC:
                port, channel = drums, 9
                drums += 1
            else:
                port, local = divmod(pitched, 15)
                channel = local + (local >= 9)
                pitched += 1
            if port >= 128:
                raise ValueError("Too many independent parts or overlapping pitches for MIDI ports")
            yield chair, i, layer, port, channel


def _track_name(chair, layer):
    return f"{chair.label} [{chair.code}]" + (f" · overlap {layer + 1}" if layer else "")


def write_midi(score, path, *, playback=False):
    """Write concert MIDI with either the inferred tempo map or acoustic timings.

    Written time zero is the first score clock anchor. Acoustic time zero is the
    origin of the recording. Only attacks selected by written notes are included.
    """
    path = Path(path)
    tpq = PLAYBACK_TPQ if playback else SCORE_TPQ
    mid = mido.MidiFile(type=1, ticks_per_beat=tpq, charset="utf-8")
    notes = _notes_by_chair(score, playback)
    if playback:
        end = max((event[1] for events in notes.values() for event in events), default=0)
        tempo = [(0, 0, mido.MetaMessage("set_tempo", tempo=PLAYBACK_TEMPO))]
        title = "Acoustic timing"
    else:
        end = score.bars[-1].stop * (SCORE_TPQ // PPQ)
        tempo = _score_map(score)
        title = "Score clock"
    _append(mid.add_track(title), tempo, end)

    for chair, layer, events, port, channel in _routes(score, notes, playback):
        track = mid.add_track(_track_name(chair, layer))
        messages = [
            (0, 0, mido.MetaMessage("midi_port", port=port)),
            (0, 1, mido.Message("program_change", channel=channel, program=chair.part.gm)),
        ]
        for first, last, pitch, velocity in events:
            messages.extend(
                (
                    (
                        first,
                        3,
                        mido.Message("note_on", channel=channel, note=pitch, velocity=velocity),
                    ),
                    (last, 2, mido.Message("note_off", channel=channel, note=pitch, velocity=0)),
                )
            )
        _append(track, messages, end)

    with output_file(path) as temporary:
        mid.save(filename=temporary)
    return path
