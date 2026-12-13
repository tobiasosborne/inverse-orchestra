"""Grade an independently frozen live-chamber run with local references only."""

import argparse
import json
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import soundfile as sf

from experiments.conductor import Clock
from experiments.provenance import _root_path, file_sha256

from .beethoven_grade import read_musicxml
from .live_acquire import (
    ARMS,
    GRADE_SOURCES,
    MODES,
    _record,
    inventory,
    prediction_records,
    select_midi,
)
from .live_grader import (
    grade_attacks,
    grade_clock,
    grade_written,
    read_attacks,
    read_reference,
    summarize,
)
from .live_midi import grade_native_bars, grade_nominal_bars, read_midi, verify_native_score


def _reference_archive(repo, run, seal, panel):
    grade = _root_path(repo, run / "grading")
    receipt = json.loads(_root_path(repo, grade / "acquisition.json").read_bytes())
    expected = {f"alignment/{r['id']}.csv" for r in panel["recordings"]} | {"musicnet_midis.tar.gz"}
    if receipt["prediction_seal"] != seal or set(receipt["files"]) != expected:
        raise ValueError("References were released for a different prediction seal or panel")
    for name, digest in receipt["files"].items():
        if file_sha256(_root_path(repo, grade / name)) != digest:
            raise ValueError("Reference changed after acquisition")
    return grade, receipt


def _score_context(repo, grade, reference, recording, midi_map, track_maps, native_scores):
    midi = native = None
    checks = {}
    if midi_map and recording in midi_map:
        path = _root_path(repo, grade / "midi" / f"{recording}.mid")
        mapping = {int(k): i for k, i in track_maps.get(recording, {}).items()}
        try:
            midi = read_midi(path, track_map=mapping)
        except (ValueError, EOFError, OSError) as exc:
            checks["midi_error"] = str(exc)
        checks["midi_source_sha256"] = file_sha256(path)
        checks["midi_archive_member"] = midi_map[recording]
    if recording in native_scores:
        spec = native_scores[recording]
        path = _root_path(repo, spec["path"])
        try:
            native, checks["native_reconciliation"] = verify_native_score(
                reference,
                path,
                part_map=spec["part_map"],
                concert_pitch=spec.get("concert_pitch", False),
            )
        except (ValueError, OSError, ParseError, BadZipFile) as exc:
            checks["native_error"] = str(exc)
        if path.is_file():
            checks["native_source_sha256"] = file_sha256(path)
    return midi, native, checks


def _clock_grade(folder, attempt, reference, attacks, midi, native, mode):
    scope = mode != "ungrouped"
    score = None
    failure = attempt.get("failure")
    if not failure:
        try:
            score = read_musicxml(
                folder / attempt["musicxml"], attempt["part_map"], concert_pitch=True
            )
            if not scope and len(score.parts) > 1:
                raise ValueError("The ungrouped arm requires one anonymous written part")
        except (ValueError, OSError, ParseError, BadZipFile) as exc:
            failure = str(exc)
            score = None
    clock = clock_error = None
    if not failure and "clock" in attempt:
        try:
            clock = Clock.from_dict(attempt["clock"])
        except (TypeError, ValueError, KeyError) as exc:
            clock_error = str(exc)
    result = (
        grade_attacks(attacks, reference, section=scope)
        | grade_written(score, reference, section=scope)
        | grade_clock(clock, reference)
        | grade_native_bars(score, native, section=scope)
        | grade_nominal_bars(score, reference, midi, section=scope)
    )
    proposed = len(attacks)
    written = len(score.notes) if score is not None else 0
    result["placement"] = {
        "proposed": proposed,
        "written": written,
        "unwritten": proposed - written,
        "included_fraction": written / proposed if proposed else None,
    }
    if failure:
        result["failure"] = failure
    if clock_error:
        result["clock_error"] = clock_error
    return result


def grade_run(repo, run, seal, output, *, midi_members=None, midi_tracks=None, native_scores=None):
    """Use the signed first predictions and previously released local reference data."""
    repo = Path(repo).resolve(strict=True)
    run = _root_path(repo, run)
    attempts = prediction_records(repo, run, seal)
    panel = inventory(repo)
    folder, source = _reference_archive(repo, run, seal, panel)
    midi_tracks, native_scores = midi_tracks or {}, native_scores or {}
    if midi_members:
        midi_dest = _root_path(repo, folder / "midi")
        for row in panel["recordings"]:
            _root_path(repo, midi_dest / f"{row['id']}.mid")
        select_midi(folder / "musicnet_midis.tar.gz", midi_members, midi_dest)
    grades = {mode: {arm: {} for arm in ARMS} for mode in MODES}
    references = {}
    for row in panel["recordings"]:
        ident, key = row["id"], row["audio"]["sha256"]
        info = sf.info(run / "inputs" / "audio" / f"{key}.wav")
        reference = read_reference(
            folder / "alignment" / f"{ident}.csv", frames=info.frames, sample_rate=info.samplerate
        )
        midi, native, context = _score_context(
            repo, folder, reference, ident, midi_members, midi_tracks, native_scores
        )
        references[ident] = reference.diagnostics | context
        for mode, clocks in attempts[key].items():
            dest = run / "predictions" / key / mode
            attacks = read_attacks(dest / "attacks.json")
            for arm, record in clocks.items():
                grades[mode][arm][ident] = _clock_grade(
                    dest, record, reference, attacks, midi, native, mode
                )
    report = {
        "experiment": "chamber-live/1",
        "prediction_seal": seal,
        "reference_files": source["files"],
        "inference_arms": list(ARMS),
        "primary_mode": "ungrouped",
        "primary_metric": "elapsed_pitch_span",
        "duration_convention": "source MIDI gate. See per-movement gate ratios, nominal durations and onset-only scores.",
        "clock_metric": "fraction of valid anchors within tolerance, zero on failure",
        "references": references,
        "per_recording": grades,
        "summary": summarize(grades, panel["recordings"]),
        "grading_sources": {str(p): file_sha256(repo / p) for p in GRADE_SOURCES},
    }
    _record(_root_path(repo, output), report)
    return report


def _read_optional(path):
    return json.loads(path.read_bytes()) if path is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--digest", required=True, help="Independent prediction seal SHA-256")
    parser.add_argument(
        "--midi-members", type=Path, help="Independent mapping of recording IDs to archive members"
    )
    parser.add_argument(
        "--midi-tracks", type=Path, help="Explicit track index to section maps if necessary"
    )
    parser.add_argument(
        "--native-scores", type=Path, help="Independently reviewed MusicXML and part maps"
    )
    args = parser.parse_args()
    result = grade_run(
        Path.cwd(),
        args.run,
        args.digest,
        args.output,
        midi_members=_read_optional(args.midi_members),
        midi_tracks=_read_optional(args.midi_tracks),
        native_scores=_read_optional(args.native_scores),
    )
    print(
        json.dumps(
            result["summary"]["ungrouped"]["paired_work_differences"]["elapsed_pitch_span"],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
