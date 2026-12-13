"""Compare a frozen print reference with one explicitly named MIDI track.

This is a post-hoc proxy audit, not a prediction grader. It reports exact raw
positions and a separate first-attack translation diagnostic in MIDI quarter
notes. It performs no time scaling, pitch shifting, or performance alignment.
MIDI text and lyric meta-events are ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import median

import mido

from scripts.urlicht_print import load


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def midi_track(path, expected_sha, track_name):
    """Read and pair notes from a uniquely named MIDI track; ignore lyrics."""
    if digest(path) != expected_sha.lower():
        raise ValueError("MIDI digest mismatch")
    midi = mido.MidiFile(path)
    if midi.type not in (0, 1):
        raise ValueError("Asynchronous MIDI files do not have a shared timeline")
    selected = [
        track
        for track in midi.tracks
        if track.name.strip().casefold() == track_name.strip().casefold()
    ]
    if len(selected) != 1:
        raise ValueError("Select one uniquely named MIDI track")
    if midi.ticks_per_beat <= 0:
        raise ValueError("Unsupported MIDI time division")
    active = defaultdict(deque)
    notes = []
    tick = 0
    for message in selected[0]:
        tick += message.time
        if message.type == "note_on" and message.velocity > 0:
            active[message.channel, message.note].append(tick)
        elif message.type == "note_off" or (message.type == "note_on" and message.velocity == 0):
            key = message.channel, message.note
            if not active[key]:
                raise ValueError("MIDI note-off without a corresponding note-on")
            start = active[key].popleft()
            if tick <= start:
                raise ValueError("Nonpositive MIDI note duration")
            notes.append(
                {
                    "onset": Fraction(start, midi.ticks_per_beat),
                    "duration": Fraction(tick - start, midi.ticks_per_beat),
                    "pitch": message.note,
                }
            )
    if any(active.values()):
        raise ValueError("MIDI note-on without a corresponding note-off")
    if not notes:
        raise ValueError("Selected MIDI track has no notes")
    notes.sort(key=lambda note: (note["onset"], note["pitch"], note["duration"]))
    meta = {"time_signatures": [], "tempo_count": 0}
    for track in midi.tracks:
        tick = 0
        for message in track:
            tick += message.time
            if message.type == "time_signature":
                meta["time_signatures"].append(
                    {
                        "quarter": str(Fraction(tick, midi.ticks_per_beat)),
                        "numerator": message.numerator,
                        "denominator": message.denominator,
                    }
                )
            elif message.type == "set_tempo":
                meta["tempo_count"] += 1
    return notes, {"ticks_per_quarter": midi.ticks_per_beat, **meta}


def _metrics(matched, predicted, reference):
    return {
        "matched": matched,
        "midi": predicted,
        "print": reference,
        "precision": matched / predicted if predicted else None,
        "recall": matched / reference if reference else None,
        "f1": 2 * matched / (predicted + reference) if predicted + reference else None,
    }


def _summary(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "min": str(ordered[0]),
        "median": str(median(ordered)),
        "max": str(ordered[-1]),
    }


def meter_comparison(data, validated, metadata, offset):
    """Check MIDI meter state at print bar starts after an explicit offset."""
    changes = defaultdict(set)
    for event in metadata["time_signatures"]:
        changes[Fraction(event["quarter"])].add((event["numerator"], event["denominator"]))
    ordered = sorted(changes.items())
    totals = Counter()
    exceptions = []
    for bar in data["bars"]:
        position = validated["bar_starts"][bar["bar"]] + offset
        applicable = [values for when, values in ordered if when <= position]
        if not applicable or len(applicable[-1]) != 1:
            totals["unknown_or_conflicting"] += 1
            exceptions.append({"bar": bar["bar"], "kind": "unknown_or_conflicting"})
            continue
        midi_meter = next(iter(applicable[-1]))
        printed = tuple(bar["meter"])
        if midi_meter == printed:
            totals["literal_match"] += 1
        elif Fraction(4 * midi_meter[0], midi_meter[1]) == Fraction(4 * printed[0], printed[1]):
            totals["different_signature_equal_nominal_extent"] += 1
            exceptions.append(
                {"bar": bar["bar"], "kind": "equal_nominal_extent", "midi_meter": midi_meter}
            )
        else:
            totals["different_nominal_extent"] += 1
            exceptions.append(
                {"bar": bar["bar"], "kind": "different_nominal_extent", "midi_meter": midi_meter}
            )
    bar_starts = {value + offset for value in validated["bar_starts"].values()}
    end = validated["total_quarters"] + offset
    midbar = [str(when) for when, _ in ordered if offset < when < end and when not in bar_starts]
    return {"counts": dict(totals), "exceptions": exceptions, "midbar_declarations": midbar}


def compare(data, validated, midi):
    """Compare exact multisets and separately describe paired-order drift."""
    if not data["complete"]:
        raise ValueError("This comparison requires a complete print reference")
    reference = [
        {
            "onset": span["start"],
            "duration": span["end"] - span["start"],
            "pitch": span["item"]["pitch"],
            "bar": span["item"]["bar"],
        }
        for span in validated["spans"]
        if span["kind"] == "notes"
    ]
    if not reference or not midi:
        raise ValueError("Both sources need notes")
    shift = midi[0]["onset"] - reference[0]["onset"]

    def tally(delta, duration):
        fields = ("onset", "pitch", "duration") if duration else ("onset", "pitch")
        ref = Counter(tuple(n[f] for f in fields) for n in reference)
        aligned = [{**n, "onset": n["onset"] - delta} for n in midi]
        pred = Counter(tuple(n[f] for f in fields) for n in aligned)
        return _metrics(sum((ref & pred).values()), sum(pred.values()), sum(ref.values()))

    pairs = list(zip(reference, midi))
    drift = [b["onset"] - shift - a["onset"] for a, b in pairs]
    durations = [b["duration"] - a["duration"] for a, b in pairs]
    overlap_count = sum(
        current["onset"] < previous["onset"] + previous["duration"]
        for previous, current in pairwise(midi)
    )
    bins = []
    total_bars = len(data["bars"])
    for block in range(8):
        low, high = 1 + block * total_bars // 8, (block + 1) * total_bars // 8
        chosen = [(a, b) for a, b in pairs if low <= a["bar"] <= high]
        bins.append(
            {
                "first_bar": low,
                "last_bar": high,
                "paired": len(chosen),
                "pitch_equal": sum(a["pitch"] == b["pitch"] for a, b in chosen),
                "onset_drift": _summary([b["onset"] - shift - a["onset"] for a, b in chosen]),
            }
        )
    return {
        "raw": {"pitch_onset": tally(Fraction(0), False), "exact_span": tally(Fraction(0), True)},
        "first_attack_offset_diagnostic": {
            "midi_minus_print_quarters": str(shift),
            "pitch_onset": tally(shift, False),
            "exact_span": tally(shift, True),
        },
        "paired_attack_order": {
            "pairs": len(pairs),
            "equal_pitch": sum(a["pitch"] == b["pitch"] for a, b in pairs),
            "equal_onset_after_first_attack_offset": sum(value == 0 for value in drift),
            "equal_duration": sum(value == 0 for value in durations),
            "shorter_midi_duration": sum(value < 0 for value in durations),
            "longer_midi_duration": sum(value > 0 for value in durations),
            "onset_drift_quarters": _summary(drift),
            "duration_error_quarters": _summary(durations),
            "nonzero_duration_error_quarters": _summary([value for value in durations if value]),
            "midi_overlapping_adjacent_notes": overlap_count,
            "by_print_bar_octile": bins,
        },
        "caveat": "Ordinal pairs are a positional diagnostic, not note matching if notes are inserted or deleted. MIDI metric ticks are not performed seconds, and anchoring a first attack does not verify time alignment, meter, pitch spelling or a complete orchestral score.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "reference-sha256", "midi", "midi-sha256", "track-name", "output"):
        p.add_argument("--" + name, required=True)
    args = p.parse_args()
    data, valid = load(args.reference, args.reference_sha256)
    midi, metadata = midi_track(args.midi, args.midi_sha256, args.track_name)
    result = compare(data, valid, midi)
    offset = Fraction(result["first_attack_offset_diagnostic"]["midi_minus_print_quarters"])
    result["meter_after_first_attack_offset"] = meter_comparison(data, valid, metadata, offset)
    result.update(
        reference_sha256=args.reference_sha256.lower(),
        midi_sha256=args.midi_sha256.lower(),
        track_name=args.track_name,
        midi_metadata=metadata,
    )
    with Path(args.output).open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
