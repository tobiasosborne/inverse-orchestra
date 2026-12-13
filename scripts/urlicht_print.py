"""Validate a local, digest-bound, monophonic print transcription.

This generic module contains no score data. Durations and offsets are measured
in quarter notes. The validator accounts for ties that span physical bars and
requires notes, rests and explicitly unresolved spans to partition the movement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _frac(value):
    if not isinstance(value, str):
        raise TypeError("Positions and durations must be exact rational strings")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("Invalid rational value") from exc


def validate(data):
    """Return absolute ordered events; reject gaps, overlaps and malformed notation."""
    if not isinstance(data, dict) or data.get("format") != "urlicht-print/1":
        raise ValueError("Unknown transcription format")
    bars = data.get("bars")
    if not isinstance(bars, list) or not bars:
        raise ValueError("A nonempty physical bar list is required")
    offsets = {}
    lengths = {}
    cursor = Fraction(0)
    for ordinal, bar in enumerate(bars, 1):
        if bar.get("bar") != ordinal or type(bar.get("bar")) is not int:
            raise ValueError("Bar ordinals must be contiguous and one-based")
        meter = bar.get("meter")
        if (
            not isinstance(meter, list)
            or len(meter) != 2
            or any(type(n) is not int or n <= 0 for n in meter)
        ):
            raise ValueError("Invalid meter")
        length = _frac(bar.get("length"))
        if length <= 0 or length > Fraction(4 * meter[0], meter[1]):
            raise ValueError("Invalid physical-bar length")
        offsets[ordinal] = cursor
        lengths[ordinal] = length
        cursor += length
    total = cursor
    spans = []
    for kind in ("notes", "rests", "unresolved"):
        items = data.get(kind)
        if not isinstance(items, list):
            raise TypeError(f"Missing {kind} list")
        for item in items:
            bar = item.get("bar")
            if type(bar) is not int or bar not in offsets:
                raise ValueError("Span references an unknown bar")
            offset, duration = _frac(item.get("offset")), _frac(item.get("duration"))
            if offset < 0 or offset >= lengths[bar] or duration <= 0:
                raise ValueError("Invalid in-bar offset or duration")
            start, end = offsets[bar] + offset, offsets[bar] + offset + duration
            if end > total:
                raise ValueError("Span ends after the movement")
            if kind != "notes" and offset + duration > lengths[bar]:
                raise ValueError("Rests and unresolved spans must be split at barlines")
            if kind == "notes":
                step, alter, octave, pitch = (
                    item.get(k) for k in ("step", "alter", "octave", "pitch")
                )
                if (
                    step not in STEPS
                    or type(alter) is not int
                    or type(octave) is not int
                    or type(pitch) is not int
                    or not 0 <= pitch <= 127
                    or pitch != 12 * (octave + 1) + STEPS[step] + alter
                ):
                    raise ValueError("Invalid concert pitch or spelling")
            if kind == "unresolved" and not item.get("reason"):
                raise ValueError("Unresolved spans require a reason")
            spans.append({"kind": kind, "start": start, "end": end, "item": item})
    spans.sort(key=lambda x: (x["start"], x["end"], x["kind"]))
    cursor = Fraction(0)
    for span in spans:
        if span["start"] != cursor:
            raise ValueError("The solo line contains an overlap or uncovered interval")
        cursor = span["end"]
    if cursor != total:
        raise ValueError("The solo line does not cover the full movement")
    if data.get("complete") is True and data["unresolved"]:
        raise ValueError("A complete reference cannot contain unresolved spans")
    if type(data.get("complete")) is not bool:
        raise ValueError("Declare whether the reference is complete")
    return {"total_quarters": total, "bar_starts": offsets, "spans": spans}


def load(path, expected_sha256):
    """Check the independently retained digest before parsing the local reference."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256.lower():
        raise ValueError("Reference digest mismatch")
    data = json.loads(raw)
    return data, validate(data)


def verify_sources(data, sources):
    """Check every declared source role against a caller-supplied local file."""
    expected = data.get("provenance", {}).get("source_sha256")
    if not isinstance(expected, dict) or not expected or set(expected) != set(sources):
        raise ValueError("Every declared source role needs exactly one local file")
    for role, digest in expected.items():
        if (
            not isinstance(digest, str)
            or hashlib.sha256(Path(sources[role]).read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Source digest mismatch: {role}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="verify every declared source",
    )
    args = parser.parse_args()
    data, result = load(args.reference, args.reference_sha256)
    if args.source:
        sources = {}
        for value in args.source:
            role, separator, path = value.partition("=")
            if not separator or not role or not path or role in sources:
                parser.error("Each --source must name a unique ROLE=PATH")
            sources[role] = path
        verify_sources(data, sources)
    print(
        json.dumps(
            {
                "complete": data["complete"],
                "bars": len(data["bars"]),
                "notes": len(data["notes"]),
                "rests": len(data["rests"]),
                "unresolved": len(data["unresolved"]),
                "total_quarters": str(result["total_quarters"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
