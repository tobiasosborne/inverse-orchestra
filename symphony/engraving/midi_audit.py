"""Reconstruct timing, routing, and attacks from the MIDI bytes being delivered."""

import re
from collections import Counter
from fractions import Fraction

import mido

from orchestra.parts import PERC
from symphony.score import PPQ

from ._audit import compare, require

_NAME = re.compile(r"^(.*) \[(S\d+D\d+)\](?: · overlap (\d+))?$")
_KEYS = dict(
    zip(
        ["Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"]
        + [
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
        ],
        [(fifths, mode) for mode in ("major", "minor") for fifths in range(-7, 8)],
        strict=True,
    )
)


def _absolute(track):
    tick = 0
    for msg in track:
        tick += msg.time
        yield tick, msg


def _global_track(track, tpq):
    tempo = {}
    meters = {}
    keys = {}
    markers = {}
    end = None
    for tick, msg in _absolute(track):
        quarter = Fraction(tick, tpq)
        if msg.type == "set_tempo":
            require(quarter not in tempo and msg.tempo > 0, f"Invalid tempo at {quarter} quarters")
            tempo[quarter] = msg.tempo
        elif msg.type == "time_signature":
            require(quarter not in meters, f"Repeated meter at {quarter} quarters")
            meters[quarter] = msg.numerator, msg.denominator
        elif msg.type == "key_signature":
            require(quarter not in keys, f"Repeated key at {quarter} quarters")
            keys[quarter] = _KEYS[msg.key]
        elif msg.type == "marker":
            require(quarter not in markers, f"Duplicate MIDI marker at {quarter} quarters")
            markers[quarter] = msg.text
        elif msg.type == "end_of_track":
            require(end is None and msg is track[-1], "Misplaced conductor track terminator")
            end = tick
        else:
            require(msg.type == "track_name" and tick == 0, f"Unexpected conductor event {msg}")
    require(end is not None, "Missing conductor track terminator")
    return tempo, meters, keys, markers, end


def _track_notes(track, chair, limit, routing):
    port = program = channel = None
    note_on = {}
    result = []
    end = None
    for tick, msg in _absolute(track):
        if msg.type == "midi_port":
            require(tick == 0 and port is None, f"Misplaced MIDI port in {track.name}")
            port = msg.port
        elif msg.type == "program_change":
            require(tick == 0 and program is None, f"Misplaced program change in {track.name}")
            program, channel = msg.program, msg.channel
        elif msg.type in ("note_on", "note_off"):
            require(
                program is not None and channel == msg.channel, f"Wrong channel in {track.name}"
            )
            if msg.type == "note_on" and msg.velocity:
                require(msg.note not in note_on, f"Ambiguous repeated {msg.note} in {track.name}")
                note_on[msg.note] = tick, msg.velocity
            else:
                require(msg.note in note_on, f"Unexpected note-off {msg.note} in {track.name}")
                start, velocity = note_on.pop(msg.note)
                require(start < tick, f"Empty MIDI note in {track.name}")
                result.append((chair.code, start, tick, msg.note, velocity))
        elif msg.type == "end_of_track":
            require(end is None and msg is track[-1], f"Misplaced terminator in {track.name}")
            end = tick
        else:
            require(
                msg.type == "track_name" and tick == 0, f"Unexpected event {msg} in {track.name}"
            )
    require(port is not None and 0 <= port < 128, f"Missing or invalid MIDI port in {track.name}")
    require(program == chair.part.gm, f"Wrong instrument program in {track.name}")
    require(
        (channel == 9) == (chair.section == PERC), f"Invalid instrument channel in {track.name}"
    )
    require((port, channel) not in routing, f"Shared MIDI port/channel for {track.name}")
    require(not note_on and end == limit, f"Unclosed notes or wrong track end in {track.name}")
    routing.add((port, channel))
    return result


def _check_score_map(score, tempos, meters, keys, markers, end, tpq):
    expected_meters = {}
    expected_keys = {}
    expected_markers = {}
    for i, bar in enumerate(score.bars):
        previous = score.bars[i - 1] if i else None
        at = Fraction(bar.start, PPQ)
        meter, key = bar.meter, (bar.fifths, bar.mode)
        if previous is None or meter != previous.meter:
            expected_meters[at] = meter
        if previous is None or key != (previous.fifths, previous.mode):
            expected_keys[at] = key
        if bar.short:
            label = "Pickup" if i == 0 else "Short final bar"
            expected_markers[at] = f"{label}: {bar.stop - bar.start}/24 quarters"
    require(meters == expected_meters, "MIDI meter map differs from the score")
    require(keys == expected_keys, "MIDI key map differs from the score")
    require(markers == expected_markers, "MIDI partial-measure markers differ from the score")
    require(Fraction(end, tpq) == Fraction(score.bars[-1].stop, PPQ), "Wrong end of score MIDI")
    require(
        list(tempos) == [Fraction(t, PPQ) for t, _ in score.clock[:-1]], "Missing tempo anchors"
    )

    elapsed = 0.0
    max_error = 0.0
    for ((start, a), (stop, b)), rate in zip(
        zip(score.clock, score.clock[1:]), tempos.values(), strict=True
    ):
        length = (stop - start) / PPQ
        from_file = rate * length / 1e6
        require(
            abs(from_file - (b - a)) <= length * 0.50001e-6, f"Wrong MIDI tempo at tick {start}"
        )
        elapsed += from_file
        max_error = max(max_error, abs(elapsed - (b - score.clock[0][1])))
    return max_error


def audit_midi(score, path, *, playback=False):
    """Audit the concert MIDI parse against the score or the retained acoustic attacks."""
    mid = mido.MidiFile(filename=path, charset="utf-8")
    tpq = mid.ticks_per_beat
    require(mid.type == 1 and tpq > 0 and mid.tracks, "Expected type 1, PPQ-based MIDI")
    tempi, meters, keys, markers, end = _global_track(mid.tracks[0], tpq)
    if playback:
        require(tempi == {Fraction(0): 500_000}, "Unexpected acoustic MIDI clock")
        require(not (meters or keys or markers), "Unexpected score changes in acoustic MIDI")
        units_per_second = 2 * tpq
        max_error = 0.0
    else:
        require(tpq % PPQ == 0, "MIDI PPQ cannot represent the written grid")
        max_error = _check_score_map(score, tempi, meters, keys, markers, end, tpq)

    chairs = {chair.code: chair for chair in score.chairs}
    actual = Counter()
    routes = set()
    track_layers = Counter()
    for track in mid.tracks[1:]:
        match = _NAME.fullmatch(track.name)
        require(match is not None, f"Invalid MIDI chair identity in {track.name!r}")
        label, code, layer = match.groups()
        require(
            code in chairs and chairs[code].label == label, f"Unexpected MIDI chair {track.name}"
        )
        track_layers[code, int(layer) if layer is not None else 1] += 1
        require(playback or layer is None, "Unexpected overlap track in score MIDI")
        events = _track_notes(track, chairs[code], end, routes)
        require(events, f"Empty MIDI player track {track.name}")
        actual.update(events)
    require(all(count == 1 for count in track_layers.values()), "Duplicate chair/overlap tracks")
    for code in chairs:
        count = sum(key[0] == code for key in track_layers)
        require(
            all((code, layer) in track_layers for layer in range(1, count + 1)),
            f"Invalid layers for {code}",
        )

    expected = Counter()
    for note, attack in score.rows():
        if playback:
            start = round(attack.start * units_per_second)
            stop = round(attack.end * units_per_second)
            if stop == start:
                stop += 1
            max_error = max(
                max_error,
                abs(start / units_per_second - attack.start),
                abs(stop / units_per_second - attack.end),
            )
        else:
            start = Fraction(note.start * tpq, PPQ)
            stop = Fraction(note.stop * tpq, PPQ)
        expected[attack.chair.code, start, stop, attack.pitch, attack.velocity] += 1
    compare(actual, expected, "MIDI attacks")
    if playback:
        require(end == max((note[2] for note in actual), default=0), "Wrong acoustic MIDI end")
    return {
        "attacks": actual.total(),
        "chair_tracks": len(track_layers),
        "tempo_changes": len(tempi),
        "maximum_clock_error_seconds": max_error,
    }
