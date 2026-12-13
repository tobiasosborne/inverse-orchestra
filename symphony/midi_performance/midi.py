"""Read a concert-pitch Standard MIDI File onto a single, unquantized clock."""

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import mido

from experiments.colours.modal import ROUTES
from orchestra.parts import PARTS, PERC
from symphony.score import Chair

# Program bytes are zero based. Combined harp and organ manuals split by register.
PROGRAMS = {p.gm: i for i, p in enumerate(PARTS) if p.gm not in (0, 19, 46)}
NAMES = {p.name.casefold(): i for i, p in enumerate(PARTS)}
MAX_BYTES = 2 * 1024**2
MAX_NOTES = 30_000
MAX_SECONDS = 900


@dataclass(frozen=True)
class Event:
    """One attack, its key release, and its sounding gate (possibly pedalled)."""

    index: int
    track: int
    port: int
    channel: int  # 1..16
    program: int | None
    mapped: bool
    chair: Chair
    pitch: int
    velocity: int
    start_tick: int
    start_s: float
    key_up_tick: int
    key_up_s: float
    end_tick: int
    end_s: float


@dataclass(frozen=True)
class Fader:
    port: int
    channel: int
    time_s: float
    gain: float


@dataclass(frozen=True)
class Performance:
    source_sha256: str
    format: int
    ppq: int
    seconds: float
    events: tuple[Event, ...]
    messages: dict[str, int]
    ignored: dict[str, int]
    overrides: tuple[str, ...]
    faders: tuple[Fader, ...]


def _overrides(rules):
    result = {}
    for rule in rules:
        address, _, name = rule.partition("=")
        track, sep, channel = address.partition(":")
        if not track.isdecimal() or (sep and not (channel.isdecimal() and 1 <= int(channel) <= 16)):
            raise ValueError(f"Expected TRACK[:CHANNEL]=PART, got {rule!r}")
        key = (int(track), int(channel) if sep else None)
        if key in result:
            raise ValueError(f"Duplicate mapping for {address}")
        if name.casefold() not in NAMES:
            raise ValueError(
                f"Unknown part {name!r}. Choose from " + ", ".join(p.name for p in PARTS)
            )
        result[key] = NAMES[name.casefold()]
    return result


def _section(program, channel, pitch, override, location):
    if override in (14, 19):
        section = override + int(pitch < PARTS[override].low)
    elif override is not None:
        section = override
    elif channel == 10:
        if program not in (None, 0):
            raise ValueError(f"{location} unsupported drum kit {program}, supply --part")
        section = PERC
    elif program == 46:
        section = 14 if pitch >= 48 else 15
    elif program == 19:
        section = 19 if pitch >= 54 else 20
    elif program in PROGRAMS:
        section = PROGRAMS[program]
    else:
        raise ValueError(f"{location} unsupported or missing program {program}, supply --part")
    if section == PERC and pitch not in ROUTES:
        raise ValueError(f"{location} unsupported percussion key {pitch}")
    part = PARTS[section]
    if not part.low <= pitch <= part.high:
        raise ValueError(
            f"{location} concert pitch {pitch} outside {part.name} range "
            f"{part.low}..{part.high}, check transposition or supply --part"
        )
    return section


def _load(data):
    stream = BytesIO(data)
    try:
        midi = mido.MidiFile(file=stream, clip=False)
    except (
        OSError,
        EOFError,
        IndexError,
        KeyError,
        ValueError,
        OverflowError,
        struct.error,
    ) as exc:
        raise ValueError("Malformed Standard MIDI File") from exc
    if stream.read(1):
        raise ValueError("Trailing bytes after declared MIDI tracks")
    if midi.type not in (0, 1) or (midi.type == 0 and len(midi.tracks) != 1):
        raise ValueError("Expected synchronous MIDI format 0 or 1")
    if midi.ticks_per_beat <= 0:
        raise ValueError("Expected positive PPQ timing, SMPTE division is unsupported")
    return midi


def _timeline(midi):
    # Stable merge. MIDI state belongs to a port and channel, even across tracks.
    rows = []
    writers = defaultdict(set)
    patches = defaultdict(set)
    for i, track in enumerate(midi.tracks):
        tick = port = 0
        for j, msg in enumerate(track):
            if msg.type == "end_of_track" and j != len(track) - 1:
                raise ValueError(f"Track {i} has data after its end marker")
            if msg.time > 0x0FFFFFFF:
                raise ValueError("Invalid MIDI delta time")
            tick += msg.time
            if msg.type == "midi_port":
                port = msg.port
            if msg.type == "program_change":
                address = tick, port, msg.channel + 1
                writers[address].add(i)
                patches[address].add(msg.program)
            rows.append((tick, i, port, msg))
    rows.sort(key=lambda row: row[0])
    conflicts = {k for k in writers if len(writers[k]) > 1 and len(patches[k]) > 1}
    return rows, conflicts


def read_midi(source: Path | str | bytes, *, parts=()) -> Performance:
    """Read SMF bytes or a file. Overrides are strings like '1:2=Viola'."""
    parts = tuple(parts)
    rules = _overrides(parts)
    unused = set(rules)
    if isinstance(source, bytes):
        data = source
    else:
        path = Path(source)
        if not path.is_file():
            raise ValueError(f"Expected a regular MIDI file at {path}")
        with path.open("rb") as f:
            data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"MIDI exceeds {MAX_BYTES} bytes")
    midi = _load(data)
    rows, conflicts = _timeline(midi)
    ppq = midi.ticks_per_beat
    previous_tick = elapsed = 0
    tempo, tempo_tick = 500_000, None
    programs, held, chairs = {}, {}, {}
    pedals, deferred = set(), defaultdict(list)
    levels, faders = defaultdict(lambda: {7: 127, 11: 127}), []
    desks, messages, ignored = Counter(), Counter(), Counter()
    events = []
    attacks = 0
    for tick, track, port, msg in rows:
        # Exact integer integration across an arbitrary number of tempo changes.
        elapsed += (tick - previous_tick) * tempo
        previous_tick = tick
        now = elapsed / (ppq * 1_000_000)
        if now > MAX_SECONDS:
            raise ValueError(f"MIDI exceeds {MAX_SECONDS} s")
        kind = msg.type
        messages[kind] += 1
        if msg.is_meta:
            if kind == "set_tempo":
                if not msg.tempo or (tick == tempo_tick and msg.tempo != tempo):
                    raise ValueError(f"Zero or conflicting tempos at tick {tick}")
                tempo, tempo_tick = msg.tempo, tick
            elif kind not in ("midi_port", "end_of_track"):
                ignored[kind] += 1
            continue
        if kind == "sysex" and tuple(msg.data) == (126, 127, 9, 1):
            if tick or programs or levels or pedals or attacks:
                raise ValueError("GM reset must precede all channel setup")
            continue
        if not hasattr(msg, "channel"):
            raise ValueError(f"Unsupported {kind} on track {track} at tick {tick}")
        channel = msg.channel + 1
        addr = port, channel
        where = f"Track {track}, port {port}, channel {channel}, tick {tick}."
        if kind == "program_change":
            programs[addr] = tick, msg.program
        elif kind == "control_change" and msg.control == 64:
            if msg.value >= 64:
                pedals.add(addr)
            else:
                pedals.discard(addr)
                for e in deferred.pop(addr, []):
                    events.append(replace(e, end_tick=tick, end_s=now))
        elif kind in ("note_on", "note_off"):
            key = (*addr, msg.note)
            if kind == "note_on" and msg.velocity:
                if key in held:
                    raise ValueError(f"{where} ambiguous retrigger of held key {msg.note}")
                if attacks >= MAX_NOTES:
                    raise ValueError(f"MIDI exceeds {MAX_NOTES} notes")
                selector = (track, channel) if (track, channel) in rules else (track, None)
                unused.discard(selector)
                override = rules.get(selector)
                last_change, program = programs.get(addr, (None, None))
                if override is None and (last_change, *addr) in conflicts:
                    raise ValueError(f"{where} conflicting program writers, supply --part")
                section = _section(program, channel, msg.note, override, where)
                seat = track, port, channel, section
                if seat not in chairs:
                    desks[section] += 1
                    chairs[seat] = Chair(section, desks[section])
                held[key] = {
                    "index": attacks,
                    "track": track,
                    "port": port,
                    "channel": channel,
                    "program": program,
                    "mapped": override is not None,
                    "chair": chairs[seat],
                    "pitch": msg.note,
                    "velocity": msg.velocity,
                    "start_tick": tick,
                    "start_s": now,
                }
                attacks += 1
            else:
                if key not in held:
                    raise ValueError(f"{where} orphan release of key {msg.note}")
                onset = held.pop(key)
                if tick <= onset["start_tick"]:
                    raise ValueError(f"{where} nonpositive note length")
                if kind == "note_off" and msg.velocity:
                    ignored["release_velocity"] += 1
                end = Event(**onset, key_up_tick=tick, key_up_s=now, end_tick=tick, end_s=now)
                if addr in pedals:
                    deferred[addr].append(end)
                else:
                    events.append(end)
        elif kind == "control_change":
            if msg.control in (0, 32) and msg.value == 0:
                continue
            if msg.control in (7, 11):
                gain = levels[addr]
                gain[msg.control] = msg.value
                faders.append(Fader(port, channel, now, gain[7] * gain[11] / 127**2))
            elif msg.control == 123 and not any(k[:2] == addr for k in held):
                # An exporter may finish with All Notes Off after real releases.
                continue
            elif msg.control in (1, 10, 91, 93):
                ignored[f"CC{msg.control}"] += 1
            else:
                raise ValueError(f"{where} unsupported CC{msg.control} value {msg.value}")
        elif kind == "pitchwheel" and msg.pitch == 0:
            continue
        elif kind in ("aftertouch", "polytouch"):
            ignored[kind] += 1
        else:
            raise ValueError(f"{where} unsupported {kind}")
    if held or deferred:
        raise ValueError(f"Unreleased keys or pedal holds on {attacks - len(events)} notes")
    if not events or len(events) != attacks:
        raise ValueError("Expected at least one complete MIDI note and all notes accounted for")
    if unused:
        raise ValueError(f"Unused --part mapping for {sorted(unused, key=str)}")
    return Performance(
        sha256(data).hexdigest(),
        midi.type,
        ppq,
        now,
        tuple(sorted(events, key=lambda e: e.index)),
        dict(messages),
        dict(ignored),
        parts,
        tuple(faders),
    )
