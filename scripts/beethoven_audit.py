"""Reconcile the written BSED answer key with the supplied score CSV and MIDI."""

import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import mido
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from orchestra.parts import REF_NAMES

from .beethoven_baseline import digest
from .beethoven_grade import (
    BSED,
    grade_written,
    load_reference,
    read_musicxml,
    reference_path,
    tally,
)


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def _matrix(keys, others):
    return np.equal.outer(np.asarray(keys), np.asarray(others))


def matches(compatible):
    graph = csr_matrix(compatible)
    indices = maximum_bipartite_matching(graph, perm_type="column")
    return [(i, int(j)) for i, j in enumerate(indices) if j >= 0]


def _size(compatible):
    return tally(len(matches(compatible)), compatible.shape[0], compatible.shape[1])


def score_csv_matches(score, rows):
    """Compare notation, using tolerance equivalent to the CSV's rounding."""
    notes = score.notes
    xy = _matrix([n.section for n in notes], [REF_NAMES[r["instrument"]] for r in rows])
    xy &= _matrix([float(n.pitch) for n in notes], [int(r["pitch"]) for r in rows])
    xml_meter = [f"{n.meter[0]}/{n.meter[1]}" for n in notes]
    xy &= _matrix(xml_meter, [r["time_sig"] for r in rows])
    pos = [
        int(score.measures[n.bar].label) + float(n.position * n.meter[1] / (4 * n.meter[0]))
        for n in notes
    ]
    xy &= abs(np.subtract.outer(pos, [float(r["start_meas"]) for r in rows])) <= 0.000501
    ends = np.array(
        [p + float(n.duration * n.meter[1] / (4 * n.meter[0])) for p, n in zip(pos, notes)]
    )
    csv_ends = [float(r["end_meas"]) for r in rows]
    # Release at the terminal barline is stored one decimal tick inside it.
    last_barline = int(score.measures[-1].label) + 1
    ends[ends == last_barline] -= 0.001
    exact = xy & (abs(np.subtract.outer(ends, csv_ends)) <= 0.000501)
    note_names = [score.part_names[n.part_id] for n in notes]
    aliases = {
        "Trombone alto": "Alto Trombone",
        "Trombone tenor": "Tenor Trombone",
        "Trombone bass": "Bass Trombone",
    }
    named = _matrix([aliases.get(p, p) for p in note_names], [r["part"] for r in rows])
    # Prefer matches corroborated by the source staff name. Fill the remaining
    # one-to-one matches by section, e.g. CSV aliases or unnamed unison horns.
    pairs = matches(exact & named)
    remaining = exact.copy()
    if pairs:
        i, j = np.array(pairs).T
        remaining[i, :] = False
        remaining[:, j] = False
    pairs.extend(matches(remaining))
    return xy, exact, named, pairs


def midi_notes(path):
    score = mido.MidiFile(path)
    notes, signatures = [], []
    for track in score.tracks:
        tick = 0
        open_notes = defaultdict(deque)
        for event in track:
            tick += event.time
            if event.type == "time_signature":
                signatures.append((event.numerator, event.denominator))
            if event.type == "set_tempo" and (tick != 0 or event.tempo != 500000):
                raise ValueError(f"Unexpected score MIDI tempo in {path}")
            if event.type not in ("note_on", "note_off"):
                continue
            key = event.channel, event.note
            if event.type == "note_on" and event.velocity:
                open_notes[key].append(tick)
            elif open_notes[key]:
                start = open_notes[key].popleft()
                notes.append((start, tick, event.note, REF_NAMES[track.name]))
        if any(open_notes.values()):
            raise ValueError(f"Unterminated score MIDI notes in {path}, {track.name}")
    return np.asarray(notes), score.ticks_per_beat, signatures


def midi_csv_matches(midi, ticks_per_quarter, rows):
    starts, ends, pitch, part = midi.T
    possible = _matrix(pitch, [int(r["pitch"]) for r in rows])
    possible &= _matrix(part, [REF_NAMES[r["instrument"]] for r in rows])
    ticks_per_second = 2 * ticks_per_quarter
    csv_start = np.array([float(r["start_sec"]) for r in rows]) * ticks_per_second
    csv_end = np.array([float(r["end_sec"]) for r in rows]) * ticks_per_second
    # The MIDI writer rounds onsets and offsets to integer ticks. The score
    # CSV rounds to milliseconds and may precede the MIDI conversion step.
    possible &= abs(np.subtract.outer(starts, csv_start)) <= 1.5
    durations = possible & (abs(np.subtract.outer(ends, csv_end)) <= 1.5)
    return possible, durations


def _describe_xml(note, score):
    return (
        score.measures[note.bar].label,
        str(note.position),
        str(note.duration),
        str(note.pitch),
        score.part_names[note.part_id],
    )


def _surplus_midi_matches(xml_extra, score, midi, ticks_per_quarter, rows, used):
    # Cite the shared score onset from the CSV even where a simultaneous
    # written attack is absent from it. Search only unused MIDI attacks.
    ticks_by_position = defaultdict(list)
    for row in rows:
        ticks_by_position[float(row["start_meas"])].append(
            float(row["start_sec"]) * 2 * ticks_per_quarter
        )
    available = [i for i in range(len(midi)) if i not in used]
    compatible = np.zeros((len(xml_extra), len(available)), dtype=bool)
    for i, note in enumerate(xml_extra):
        width = 4 * note.meter[0] / note.meter[1]
        position = round(int(score.measures[note.bar].label) + float(note.position) / width, 3)
        onset_options = ticks_by_position[position]
        for j, index in enumerate(available):
            start, _, pitch, part = midi[index]
            compatible[i, j] = (
                pitch == note.pitch
                and part == note.section
                and any(abs(start - a) <= 1.5 for a in onset_options)
            )
    return _size(compatible)


def audit_excerpt(index, root=BSED):
    score = load_reference(index, root)
    xml_path = reference_path(index, root)
    csv_path = reference_path(index, root, directory="CSV")
    midi_path = reference_path(index, root, directory="MIDI")
    transposed_path = reference_path(index, root, directory="MusicXML_transposed")
    rows = csv_rows(csv_path)
    xml_on, xml_exact, named, pairs = score_csv_matches(score, rows)
    midi, tpq, sig = midi_notes(midi_path)
    midi_on, midi_span = midi_csv_matches(midi, tpq, rows)
    matched_xml, matched_csv = (set(x) for x in zip(*pairs))
    midi_pairs = matches(midi_on[:, sorted(matched_csv)])
    xml_extra = [n for i, n in enumerate(score.notes) if i not in matched_xml]
    csv_extra = [r for i, r in enumerate(rows) if i not in matched_csv]
    used_midi = {i for i, _ in matches(midi_on)}
    other = read_musicxml(transposed_path, score.parts, concert_pitch=False)
    alt = grade_written(other, score)
    return {
        "meter": [list(m) for m in sorted({b.meter for b in score.measures})],
        "measure_labels": [m.label for m in score.measures],
        "first_measure_offset": str(score.measures[0].offset),
        "first_attack_position": str(min(n.position for n in score.notes if n.bar == 0)),
        "first_attack_elapsed": str(min(n.elapsed for n in score.notes)),
        "parts": {k: [score.part_names[k], *v] for k, v in score.parts.items()},
        "xml_diagnostics": score.diagnostics,
        "midi_meter": sig,
        "xml_csv_pitch_section_meter_position": _size(xml_on),
        "xml_csv_with_duration": _size(xml_exact),
        "xml_csv_with_duration_and_part_name": _size(xml_exact & named),
        "xml_csv_midi_chain_coverage": tally(len(midi_pairs), len(score.notes), len(rows)),
        "midi_csv_pitch_section_onset": _size(midi_on),
        "midi_csv_pitch_section_onset_offset": _size(midi_span),
        "xml_surplus_midi_surplus_onset": _surplus_midi_matches(
            xml_extra, score, midi, tpq, rows, used_midi
        ),
        "transposed_xml_concert_check": {k: v for k, v in alt.items() if k.endswith("absolute")},
        "xml_unmatched": [_describe_xml(n, score) for n in xml_extra],
        "csv_unmatched": [
            {k: r[k] for k in ("start_meas", "end_meas", "pitch", "part", "expression")}
            for r in csv_extra
        ],
        "sources": {str(p): digest(p) for p in (xml_path, csv_path, midi_path, transposed_path)},
    }


def audit(root=BSED):
    excerpts = {f"BSED-{i:02d}": audit_excerpt(i, root) for i in range(1, 21)}
    metadata_path = root / "04_Extra/BSED_data.csv"
    metadata = {
        r["bsedID"]: (r["measure_start"], r["measure_end"])
        for r in csv_rows(metadata_path)
        if r["splitID"] == "1"
    }
    for key, r in excerpts.items():
        r["audio_manifest_measure_labels"] = metadata[key]
    report = {}
    for metric in (
        "xml_csv_pitch_section_meter_position",
        "xml_csv_with_duration",
        "xml_csv_with_duration_and_part_name",
        "xml_csv_midi_chain_coverage",
        "midi_csv_pitch_section_onset",
        "midi_csv_pitch_section_onset_offset",
        "xml_surplus_midi_surplus_onset",
    ):
        report[metric] = tally(
            *(
                sum(r[metric][k] for r in excerpts.values())
                for k in ("correct", "predicted", "reference")
            )
        )
    report["xml_diagnostics"] = dict(
        sum((Counter(r["xml_diagnostics"]) for r in excerpts.values()), Counter())
    )
    report["measure_label_disagreements"] = [
        key
        for key, r in excerpts.items()
        if r["audio_manifest_measure_labels"] != (r["measure_labels"][0], r["measure_labels"][-1])
    ]
    return {"pooled": report, "excerpts": excerpts, "metadata_sha256": digest(metadata_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BSED)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/beethoven/reference-audit.json")
    )
    args = parser.parse_args()
    report = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["pooled"], indent=2))


if __name__ == "__main__":
    main()
