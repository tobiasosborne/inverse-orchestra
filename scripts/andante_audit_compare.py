"""Compare a sealed concert MusicXML to a local, explicitly non-strict MIDI proxy."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.andante_audit import json_default, midi_as_quarters, pairs, prf, verified
from scripts.mahler_reference_grade import read_musicxml

CHAIR = re.compile(r"^(.*) (I|II|III|IV|V|VI|VII|VIII|[1-9][0-9]*)$")
FACTORS = (Fraction(1, 2), Fraction(2, 3), Fraction(1), Fraction(3, 2), Fraction(2))


def name_map(root):
    """Project chairs to same-named sections, keeping each event's multiplicity."""
    mapping = {}
    for score_part in root.findall("./part-list/score-part"):
        name = score_part.findtext("part-name") or ""
        suffix = CHAIR.fullmatch(name)
        mapping[score_part.get("id")] = suffix.group(1) if suffix else name
    return mapping


def measure_extents(part):
    divisions = None
    result = []
    for measure in part.findall("measure"):
        cursor = extent = Fraction(0)
        prior = None
        for item in measure:
            if item.tag == "attributes" and item.findtext("divisions"):
                divisions = int(item.findtext("divisions"))
                if divisions <= 0:
                    raise ValueError("bad MusicXML divisions")
            elif item.tag in ("backup", "forward"):
                if divisions is None:
                    raise ValueError("missing MusicXML divisions")
                step = Fraction(int(item.findtext("duration")), divisions)
                cursor += step if item.tag == "forward" else -step
                if cursor < 0:
                    raise ValueError("backup before measure start")
                extent = max(extent, cursor)
            elif item.tag == "note" and item.find("grace") is None:
                if divisions is None:
                    raise ValueError("missing MusicXML divisions")
                duration = Fraction(int(item.findtext("duration", "0")), divisions)
                if duration <= 0:
                    raise ValueError("nonpositive note duration")
                if item.find("chord") is not None:
                    if prior is None:
                        raise ValueError("chord without previous note")
                    start = prior
                else:
                    start = cursor
                    prior = cursor
                    cursor += duration
                extent = max(extent, start + duration)
        if extent <= 0:
            raise ValueError("empty or unmeasurable MusicXML measure")
        result.append(extent)
    return result


def prediction_notes(path):
    root = ET.parse(path).getroot()
    if root.tag != "score-partwise":
        raise ValueError("expected unnamespaced, partwise MusicXML")
    mapping = name_map(root)
    all_parts = root.findall("part")
    if not all_parts:
        raise ValueError("no predicted parts")
    lengths = measure_extents(all_parts[0])
    for part in all_parts[1:]:
        if measure_extents(part) != lengths:
            raise ValueError("parts do not have the same physical bar extents")
    boundaries = [Fraction(0)]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    raw, meters = read_musicxml(path, mapping)
    notes = []
    for e in raw:
        start = boundaries[e["bar"] - 1] + e["offset"]
        notes.append(
            {
                "section": e["part"],
                "pitch": e["pitch"],
                "on": start,
                "off": start + e["duration"],
                "bar": e["bar"],
            }
        )
    return notes, boundaries, meters, mapping


def scaled(notes, factor):
    return [{**e, "on": e["on"] * factor, "off": e["off"] * factor} for e in notes]


def collapse(notes, with_section):
    """Optional note-presence view; do not pretend collapsed unisons are attacks."""
    seen, output = set(), []
    for event in notes:
        key = (event["on"], event["pitch"], event["section"] if with_section else None)
        if key not in seen:
            seen.add(key)
            output.append(event)
    return output


def onset_report(pred, ref, tolerance=Fraction(1, 12)):
    report = {}
    for label, section, unique in (
        ("pitch_multiplicity", False, False),
        ("section_multiplicity", True, False),
        ("unique_pitch", False, True),
        ("unique_section_pitch", True, True),
    ):
        p = collapse(pred, section) if unique else pred
        r = collapse(ref, section) if unique else ref
        matched = pairs(p, r, tolerance, section)
        report[label] = prf(len(matched), len(p), len(r))
    by_section = {}
    for name in sorted({e["section"] for e in pred} | {e["section"] for e in ref}):
        p = [e for e in pred if e["section"] == name]
        r = [e for e in ref if e["section"] == name]
        by_section[name] = prf(len(pairs(p, r, tolerance, True)), len(p), len(r))
    report["by_section_multiplicity"] = by_section
    return report


def active_roll(events, n_frames, step, section=None):
    output = np.zeros((n_frames, 128), dtype=bool)
    for e in events:
        if section is not None and e["section"] != section:
            continue
        start = max(0, math.ceil(float(e["on"] / step) - 0.5))
        stop = min(n_frames, math.ceil(float(e["off"] / step) - 0.5))
        if stop > start and 0 <= e["pitch"] < 128:
            output[start:stop, e["pitch"]] = True
    return output


def frame_report(pred, ref, span, step=Fraction(1, 8)):
    n_frames = math.ceil(float(span / step))

    def measure(a, b):
        return prf(int(np.count_nonzero(a & b)), int(a.sum()), int(b.sum()))

    unique = measure(active_roll(pred, n_frames, step), active_roll(ref, n_frames, step))
    section_stats = {}
    tp = pred_total = ref_total = 0
    for section in sorted({e["section"] for e in pred} | {e["section"] for e in ref}):
        a, b = active_roll(pred, n_frames, step, section), active_roll(ref, n_frames, step, section)
        item = measure(a, b)
        section_stats[section] = item
        tp += item["matched"]
        pred_total += item["predicted"]
        ref_total += item["reference"]
    return {
        "step_quarters": str(step),
        "pitch_presence": unique,
        "section_pitch_presence": prf(tp, pred_total, ref_total),
        "by_section": section_stats,
    }


def ref_boundaries(grid):
    pickup = Fraction(grid["first_full_bar_tick"] - grid["first_note_tick"], grid["quarter_ticks"])
    full = Fraction(grid["bar_ticks"], grid["quarter_ticks"])
    return [Fraction(0)] + [pickup + i * full for i in range(grid["physical_bar_count"])]


def drift_report(pred_bounds, ref_bounds, factor):
    n = min(len(pred_bounds), len(ref_bounds))
    unit = ref_bounds[2] - ref_bounds[1]
    errors = [(pred_bounds[i] * factor - ref_bounds[i]) / unit for i in range(n)]
    return {
        "prediction_bar_count": len(pred_bounds) - 1,
        "proxy_bar_count": len(ref_bounds) - 1,
        "paired_boundaries": n,
        "start_error_reference_bars": str(errors[0]) if errors else None,
        "end_of_common_index_error_reference_bars": str(errors[-1]) if errors else None,
        "median_abs_error_reference_bars": float(np.median([abs(float(x)) for x in errors]))
        if errors
        else None,
        "max_abs_error_reference_bars": float(max(map(abs, errors))) if errors else None,
        "within_quarter_bar": sum(abs(x) <= Fraction(1, 4) for x in errors),
        "indexed_errors_reference_bars": [str(x) for x in errors],
    }


def bar_error_map(pred, ref, boundaries):
    """Record matched reference attacks, misses, and unmatched prediction onsets."""
    matched = pairs(pred, ref, Fraction(1, 12), True)
    used_p, used_r = {a for a, _ in matched}, {b for _, b in matched}
    result = [
        {"bar": i + 1, "matched": 0, "missed": 0, "unmatched_predicted": 0}
        for i in range(len(boundaries) - 1)
    ]
    outside = 0
    for i, event in enumerate(ref):
        bar = bisect.bisect_right(boundaries, event["on"]) - 1
        if 0 <= bar < len(result):
            result[bar]["matched" if i in used_r else "missed"] += 1
    for i, event in enumerate(pred):
        if i in used_p:
            continue
        bar = bisect.bisect_right(boundaries, event["on"]) - 1
        if 0 <= bar < len(result):
            result[bar]["unmatched_predicted"] += 1
        else:
            outside += 1
    return {"bars": result, "unmatched_predicted_outside_proxy_span": outside}


def repeated_attacks(events):
    groups = defaultdict(list)
    for e in events:
        groups[e["section"], e["pitch"]].append(e["on"])
    intervals = [
        b - a for times in groups.values() for a, b in zip(sorted(times), sorted(times)[1:])
    ]
    return {
        "events": len(events),
        "adjacent_same_section_pitch_pairs": len(intervals),
        "within_quarter_note": sum(Fraction(0) < x <= 1 for x in intervals),
        "simultaneous_same_section_pitch": sum(x == 0 for x in intervals),
    }


def block_offsets(pred, ref, grid, block_bars=24, radius_bars=12):
    """Exploratory independently optimized block shifts; not a score alignment."""
    boundaries = ref_boundaries(grid)
    unit = Fraction(grid["bar_ticks"], grid["quarter_ticks"])
    shifts = sorted({unit * Fraction(k, 3) for k in range(-3 * radius_bars, 3 * radius_bars + 1)})
    results = []
    for begin in range(0, grid["physical_bar_count"], block_bars):
        end = min(begin + block_bars, grid["physical_bar_count"])
        lo, hi = boundaries[begin], boundaries[end]
        gold = [e for e in ref if lo <= e["on"] < hi]
        candidates = []
        for shift in shifts:
            transformed = [{**e, "on": e["on"] + shift} for e in pred if lo <= e["on"] + shift < hi]
            count = len(pairs(transformed, gold, Fraction(1, 12), True))
            den = len(transformed) + len(gold)
            f1 = Fraction(2 * count, den) if den else Fraction(0)
            candidates.append((f1, shift, count, len(transformed)))
        candidates.sort(key=lambda x: (-x[0], abs(x[1]), x[1]))
        best = candidates[0]
        ties = sum(c[0] == best[0] for c in candidates)
        zero = next(c for c in candidates if c[1] == 0)
        results.append(
            {
                "first_bar_ordinal": begin + 1,
                "last_bar_ordinal": end,
                "best_shift_quarters": str(best[1]),
                "best_f1": float(best[0]),
                "matched": best[2],
                "predicted": best[3],
                "reference": len(gold),
                "zero_shift_f1": float(zero[0]),
                "tied_best_shifts": ties,
                "runner_up_gap": float(best[0] - candidates[1][0]),
            }
        )
    return results


def compare(args):
    verified(args.prediction, args.prediction_sha256)
    verified(args.proxy, args.proxy_sha256)
    prepared = json.loads(Path(args.proxy).read_text())
    grid = prepared["grid"]
    pred, pred_bounds, _, mapping = prediction_notes(args.prediction)
    raw_ref = midi_as_quarters(prepared["events"], grid)
    # Tiny MIDI grace events remain available in the raw comparison. This
    # conservative duration floor yields a second, separately reported view.
    filtered_ref = midi_as_quarters(prepared["events"], grid, min_ticks=args.min_midi_ticks)
    ref_bounds = ref_boundaries(grid)
    results = {}
    for factor in FACTORS:
        pp = scaled(pred, factor)
        results[str(factor)] = {
            "onsets_all_midi": onset_report(pp, raw_ref),
            "onsets_short_midi_excluded": onset_report(pp, filtered_ref),
            "boundary_drift": drift_report(pred_bounds, ref_bounds, factor),
        }
    best = max(
        FACTORS,
        key=lambda x: (
            results[str(x)]["onsets_short_midi_excluded"]["section_multiplicity"]["f1"] or 0
        ),
    )
    pp = scaled(pred, best)
    output = {
        "kind": "development diagnostic against a partly verified MIDI performance proxy; not a written-note grade",
        "prediction_sha256": args.prediction_sha256,
        "proxy_sha256": args.proxy_sha256,
        "min_midi_ticks": args.min_midi_ticks,
        "onset_tolerance_quarters": "1/12",
        "prediction_parts": mapping,
        "factors": results,
        "best_factor_posthoc": str(best),
        "frames_at_best_factor": frame_report(pp, filtered_ref, ref_bounds[-1]),
        "frames_raw_factor": frame_report(pred, filtered_ref, ref_bounds[-1]),
        "repeat_statistics": {
            "prediction_raw": repeated_attacks(pred),
            "prediction_at_best_factor": repeated_attacks(pp),
            "proxy_all": repeated_attacks(raw_ref),
            "proxy_short_notes_excluded": repeated_attacks(filtered_ref),
        },
        "bar_error_map_at_best_factor": bar_error_map(pp, filtered_ref, ref_bounds),
        "block_offsets_at_best_factor": block_offsets(pp, filtered_ref, grid),
        "limitations": [
            "MIDI score positions, track identities, and note events are not fully verified",
            "the factor and per-block offsets are optimized on this same comparison",
            "printed tie lengths and performance MIDI gates differ",
            "collapsed MIDI unisons and sample coverage bias count-based results",
            "common-index bar drift is geometric and does not establish musical correspondence",
            "frame measures clip to the proxy span; onset precision includes all predictions",
        ],
    }
    with Path(args.output).open("x") as f:
        json.dump(output, f, indent=2, default=json_default)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction", required=True)
    p.add_argument("--prediction-sha256", required=True)
    p.add_argument("--proxy", required=True)
    p.add_argument("--proxy-sha256", required=True)
    p.add_argument("--min-midi-ticks", type=int, default=5)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.min_midi_ticks < 0:
        raise ValueError("negative MIDI duration floor")
    compare(args)


if __name__ == "__main__":
    main()
