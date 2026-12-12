"""Independent metric-time diagnostics; no reference data is embedded in code."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

import mido


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified(path, wanted):
    if digest(path) != wanted.lower():
        raise ValueError(f"SHA-256 mismatch: {path}")


def ratio(n, d):
    return n / d if d else None


def prf(tp, predicted, reference):
    return {
        "matched": tp,
        "predicted": predicted,
        "reference": reference,
        "precision": ratio(tp, predicted),
        "recall": ratio(tp, reference),
        "f1": ratio(2 * tp, predicted + reference),
    }


def pairs(predicted, reference, tolerance, section):
    """Maximum-cardinality matching of sorted points within each exact key.

    Each predicted and reference attack is consumed at most once. The greedy
    ordered match is optimal for a common symmetric onset tolerance.
    """
    pp, rr = defaultdict(list), defaultdict(list)
    for i, e in enumerate(predicted):
        key = (e["section"], e["pitch"]) if section else e["pitch"]
        pp[key].append((e["on"], i))
    for i, e in enumerate(reference):
        key = (e["section"], e["pitch"]) if section else e["pitch"]
        rr[key].append((e["on"], i))
    answer = []
    for key in pp.keys() & rr.keys():
        a, b = sorted(pp[key]), sorted(rr[key])
        i = j = 0
        while i < len(a) and j < len(b):
            if a[i][0] < b[j][0] - tolerance:
                i += 1
            elif b[j][0] < a[i][0] - tolerance:
                j += 1
            else:
                answer.append((a[i][1], b[j][1]))
                i += 1
                j += 1
    return answer


def midi_events(path, grid):
    midi = mido.MidiFile(path)
    if midi.ticks_per_beat != grid["quarter_ticks"]:
        raise ValueError("unexpected MIDI resolution")
    signatures, events = [], []
    unmatched_on = unmatched_off = simultaneous_overlaps = 0
    track_stats = []
    for index, track in enumerate(midi.tracks):
        tick = 0
        section = grid["track_sections"].get(track.name)
        pending = defaultdict(deque)
        n_on = 0
        for message in track:
            tick += message.time
            if message.type == "time_signature":
                signatures.append((tick, message.numerator, message.denominator))
            if message.type not in ("note_on", "note_off") or section is None:
                continue
            key = (message.channel, message.note)
            if message.type == "note_on" and message.velocity:
                simultaneous_overlaps += bool(pending[key])
                pending[key].append(tick)
                n_on += 1
            elif pending[key]:
                start = pending[key].popleft()
                if tick <= start:
                    raise ValueError("nonpositive MIDI note duration")
                events.append(
                    {
                        "section": section,
                        "track": index,
                        "track_name": track.name,
                        "pitch": message.note,
                        "on_tick": start,
                        "off_tick": tick,
                    }
                )
            else:
                unmatched_off += 1
        unmatched_on += sum(map(len, pending.values()))
        track_stats.append(
            {
                "index": index,
                "name": track.name,
                "section": section,
                "note_ons": n_on,
                "end_tick": tick,
            }
        )
    if signatures != [(0, *grid["signature"])]:
        raise ValueError(f"unexpected time signatures: {signatures}")
    if unmatched_on or unmatched_off:
        raise ValueError(f"unpaired MIDI notes: on={unmatched_on}, off={unmatched_off}")
    events.sort(key=lambda e: (e["on_tick"], e["track"], e["pitch"], e["off_tick"]))
    return events, track_stats, simultaneous_overlaps


def midi_as_quarters(events, grid, min_ticks=0):
    origin, ppq = grid["first_note_tick"], grid["quarter_ticks"]
    return [
        {
            "section": e["section"],
            "pitch": e["pitch"],
            "on": Fraction(e["on_tick"] - origin, ppq),
            "off": Fraction(e["off_tick"] - origin, ppq),
        }
        for e in events
        if e["on_tick"] >= origin and e["off_tick"] - e["on_tick"] >= min_ticks
    ]


def sample_checks(sample, grid, section_map, midi):
    ppq = grid["quarter_ticks"]
    notes = []
    for e in sample["events"]:
        bar = e["bar"]
        tick = (
            grid["first_note_tick"]
            if bar == 1
            else grid["first_full_bar_tick"] + (bar - 2) * grid["bar_ticks"]
        )
        tick += Fraction(e["offset"]) * ppq
        notes.append(
            {
                "section": section_map[e["part"]],
                "pitch": e["pitch"],
                "on": Fraction(tick - grid["first_note_tick"], ppq),
                "part": e["part"],
                "bar": bar,
            }
        )
    matched = pairs(notes, midi, Fraction(1, 15), True)
    used = {a for a, _ in matched}
    by_part = defaultdict(lambda: {"sample_notes": 0, "matched": 0})
    for i, e in enumerate(notes):
        result = by_part[e["part"]]
        result["sample_notes"] += 1
        result["matched"] += i in used
    return {
        "tolerance_quarters": "1/15",
        "sample_notes": len(notes),
        "matched": len(used),
        "by_part": dict(by_part),
        "unmatched_sample": [e for i, e in enumerate(notes) if i not in used],
    }


def json_default(obj):
    if isinstance(obj, Fraction):
        return str(obj)
    raise TypeError(type(obj).__name__)


def prepare(args):
    for path, want in (
        (args.midi, args.midi_sha256),
        (args.grid, args.grid_sha256),
        (args.sample, args.sample_sha256),
        (args.mapping, args.mapping_sha256),
    ):
        verified(path, want)
    grid = json.loads(Path(args.grid).read_text())
    if grid["midi_sha256"] != args.midi_sha256:
        raise ValueError("grid MIDI provenance mismatch")
    sample = json.loads(Path(args.sample).read_text())
    mapping = json.loads(Path(args.mapping).read_text())["reference_section_map"]
    raw, tracks, overlaps = midi_events(args.midi, grid)
    notes = midi_as_quarters(raw, grid)
    checking = sample_checks(sample, grid, mapping, notes)
    onset_ticks = Counter(e["on_tick"] for e in raw)
    contents = {
        "kind": "unverified MIDI performance proxy; not a written answer key",
        "inputs": {
            "midi_sha256": args.midi_sha256,
            "grid_sha256": args.grid_sha256,
            "sample_sha256": args.sample_sha256,
            "mapping_sha256": args.mapping_sha256,
        },
        "grid": grid,
        "events": raw,
        "tracks": tracks,
        "overlapping_same_track_channel_pitch": overlaps,
        "distinct_onset_ticks": len(onset_ticks),
        "sample_check": checking,
    }
    with Path(args.output).open("x") as f:
        json.dump(contents, f, indent=2, default=json_default)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    make = sub.add_parser("prepare")
    for name in ("midi", "grid", "sample", "mapping"):
        make.add_argument("--" + name, required=True)
        make.add_argument("--" + name + "-sha256", required=True)
    make.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args)


if __name__ == "__main__":
    main()
