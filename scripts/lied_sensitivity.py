"""Post hoc evaluation of the sealed Winterreise forecasts. No inference or refitting."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.lied.measure import Reference, matches, rates
from experiments.provenance import _atomic_file, file_sha256, verify_run
from experiments.singing import FPS

from .lied_data import TEST
from .lied_grade import ANSWERS, AUDIO, FIRST, METHODS, audit

OUTPUT = Path("outputs/lied-sensitivity/sensitivity-final.json")
PUBLISHED = Path("outputs/lied/grade.json")
FORECAST_SEAL = "d04b29d24e7ea82bfc76468fd6c1e68a14796e0c94a47955d6a09d59883333ca"
LABEL_SEAL = "7387e72ba9329e5d0bcb31f0ff551da932a0665ad295bdb067a246255f11d841"
GRADE_SHA256 = "854d542f9e6a6946871d4e9440142191e244ce47a171b84a198cd569c69d1883"
BOOTSTRAP = 20_000
SEED = 6251
SHIFTS = (-120, -80, -40, 0, 40, 80, 120)
STRATA = ("unison", "octave_or_fifth", "other")


@dataclass(frozen=True)
class FrameTruth:
    voice: np.ndarray
    piano: np.ndarray
    classes: dict[str, np.ndarray]


def _shifted_times(frames, ms):
    scaled = ms * FPS
    if scaled % 1000:
        raise ValueError("Sensitivity shift must be on the frame grid")
    return (np.arange(frames) - scaled // 1000) / FPS


def frame_truth(reference, frames, voice_ms=0, piano_ms=0):
    """Evaluate a shifted reference at the unchanged 25 Hz prediction grid."""
    v = np.zeros(frames, int)
    piano = np.zeros((frames, 128), bool)
    voice_time = _shifted_times(frames, voice_ms)
    piano_time = _shifted_times(frames, piano_ms)
    # The source loader orders equal-time notes by decreasing pitch.
    # Later assignments implement the published latest-onset/lower-pitch rule.
    for (a, b), p in zip(
        np.searchsorted(voice_time, reference.voice[:, :2]), reference.voice[:, 2], strict=True
    ):
        v[a:b] = int(p)
    for (a, b), p in zip(
        np.searchsorted(piano_time, reference.piano[:, :2]), reference.piano[:, 2], strict=True
    ):
        piano[a:b, int(p)] = True
    here = np.arange(frames)
    voiced = v > 0
    unison = voiced & piano[here, v]
    harmonic = np.zeros(frames, bool)
    for delta in (-12, -7, 7, 12):
        target = v + delta
        valid = voiced & (target > 0) & (target < piano.shape[1])
        harmonic[valid] |= piano[here[valid], target[valid]]
    related = voiced & ~unison & harmonic
    return FrameTruth(
        v,
        piano,
        {"unison": unison, "octave_or_fifth": related, "other": voiced & ~unison & ~related},
    )


def frame_counts(truth, prediction):
    """Omit exact-unison vocal frames from both sides of non-unison F1."""
    pitch = np.asarray(prediction)
    if truth.voice.shape != pitch.shape or not np.isfinite(pitch).all():
        raise ValueError("Prediction and reference frame supports differ")
    present = pitch > 0
    actual = truth.voice > 0
    joint = present & actual
    correct = joint & (abs(pitch - truth.voice) <= 0.5)
    piano = truth.piano.any(axis=1)
    alone = piano & ~actual
    unison = truth.classes["unison"]
    result = {
        "frames": len(pitch),
        "voiced": int(actual.sum()),
        "detected": int(present.sum()),
        "common": int(joint.sum()),
        "correct": int(correct.sum()),
        "piano_only": int(alone.sum()),
        "piano_false": int((alone & present).sum()),
        "quiet": int((~piano & ~actual).sum()),
        "quiet_false": int((~piano & ~actual & present).sum()),
        "non_unison_voiced": int((actual & ~unison).sum()),
        "non_unison_detected": int((present & ~unison).sum()),
        "non_unison_correct": int((correct & ~unison).sum()),
    }
    for label, mask in truth.classes.items():
        result[label] = int(mask.sum())
        result[label + "_correct"] = int((mask & correct).sum())
    return result


def event_counts(voice, notes, ms=0):
    shifted = np.array(voice, copy=True)
    shifted[:, :2] += ms / 1000
    return {
        "reference_notes": len(shifted),
        "predicted_notes": len(notes),
        "attacks": matches(shifted, notes),
        "strict": matches(shifted, notes, 0.05),
        "holds": matches(shifted, notes, offset=True),
    }


def piano_sham(truth, gate=None):
    """Use the highest active annotated piano key, optionally under a fixed gate."""
    upper = np.max(truth.piano * np.arange(truth.piano.shape[1]), axis=1)
    if gate is not None:
        gate = np.asarray(gate, bool)
        if gate.shape != upper.shape:
            raise ValueError("Fixed gate has a different frame support")
        upper = np.where(gate, upper, 0)
    return upper


def _rates(c):
    if "reference_notes" in c:
        result = rates(c)
    else:
        result = {
            "pitch_f1": 2 * c["correct"] / max(1, c["voiced"] + c["detected"]),
            "voice_f1": 2 * c["common"] / max(1, c["voiced"] + c["detected"]),
            "conditional": c["correct"] / max(1, c["common"]),
            "piano_false_rate": c["piano_false"] / max(1, c["piano_only"]),
        }
    result["non_unison_pitch_f1"] = (
        2 * c["non_unison_correct"] / max(1, c["non_unison_voiced"] + c["non_unison_detected"])
    )
    for key in STRATA:
        result[key + "_recall"] = c[key + "_correct"] / c[key] if c[key] else None
    # Even an oracle allowed to select a piano pitch under a perfect gate
    # can only get a sung pitch right while that precise piano key is held.
    result["piano_copy_f1_ceiling"] = 2 * c["unison"] / max(1, c["voiced"] + c["unison"])
    return result


def panel_summary(rows):
    def pool(items):
        counts = {k: sum(row["counts"][k] for row in items) for k in items[0]["counts"]}
        return {"counts": counts, "rates": _rates(counts)}

    groups = defaultdict(list)
    for r in rows:
        groups[str(r["song"])].append(r)
    by_song = {k: pool(items) for k, items in sorted(groups.items())}
    score = {}
    for metric in next(iter(by_song.values()))["rates"]:
        known = [r["rates"][metric] for r in by_song.values() if r["rates"][metric] is not None]
        score[metric] = float(np.mean(known)) if known else None
    return {"macro": score, "by_song": by_song, "pooled": pool(rows)}


def paired(treatment, control, *, draws=BOOTSTRAP, seed=SEED, metrics=None):
    """Resample matched songs, retaining both renditions within each song."""
    left, right = treatment["by_song"], control["by_song"]
    if not left or set(left) != set(right) or draws < 1:
        raise ValueError("Expected positive draws and the complete paired song panel")
    available = left[next(iter(left))]["rates"].keys() & right[next(iter(right))]["rates"].keys()
    if metrics is not None and not set(metrics) <= available:
        raise ValueError("Requested paired outcome is missing")
    result = {}
    for metric in sorted(available if metrics is None else metrics):
        changes = {
            key: left[key]["rates"][metric] - right[key]["rates"][metric]
            for key in sorted(left)
            if left[key]["rates"][metric] is not None and right[key]["rates"][metric] is not None
        }
        if not changes:
            result[metric] = {"mean": None, "ci95": None, "songs": 0, "deltas": {}}
            continue
        d = np.array(list(changes.values()))
        index = np.random.default_rng(seed).integers(len(d), size=(draws, len(d)))
        lo, hi = np.percentile(d[index].mean(axis=1), [2.5, 97.5])
        result[metric] = {
            "mean": float(d.mean()),
            "ci95": [float(lo), float(hi)],
            "songs": len(d),
            "deltas": changes,
        }
    return result


def verified_panel():
    """Read and authenticate the existing artifacts using the published digests."""
    if file_sha256(PUBLISHED) != GRADE_SHA256:
        raise ValueError("Published grade bytes changed")
    published = json.loads(PUBLISHED.read_text())
    if (published["prediction"], published["answers"]) != (FORECAST_SEAL, LABEL_SEAL):
        raise ValueError("Published grade has a different forecast or label seal")
    forecasts, support = audit(FIRST, FORECAST_SEAL, AUDIO)
    verify_run(Path.cwd(), ANSWERS, LABEL_SEAL)
    freeze = json.loads((ANSWERS / "freeze.json").read_text())
    if freeze["settings"]["prediction"] != FORECAST_SEAL or support != published["support"]:
        raise ValueError("Evaluation release or recording support changed")
    rows = json.loads((ANSWERS / "pairs.json").read_text())
    expected = {(song, p) for song in TEST for p in ("HU33", "SC06")}
    if len(rows) != 14 or {(r["song"], r["performance"]) for r in rows} != expected:
        raise ValueError("Missing paired held recording")
    if set(forecasts) != {r["wave"] for r in rows}:
        raise ValueError("Changed forecast identity")
    return forecasts, rows, published


def write_report(path, data):
    with _atomic_file(Path(path)) as output:
        output.write((json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def _sensitivity_label(coherent, ms):
    return f"{'shared' if coherent else 'voice_only'}/{ms:+}"


def _counts_at(path, row, reference):
    """All paired offsets use the same fixed pitch track and note list."""
    timings = {
        _sensitivity_label(coherent, ms): {k: [] for k in METHODS}
        for coherent in (True, False)
        for ms in SHIFTS
    }
    sham = {}
    with np.load(path, allow_pickle=False) as data:
        n = len(data["adapted_pitch"])
        forecasts = {k: (data[f"{k}_pitch"], data[f"{k}_notes"]) for k in METHODS}
        at_zero = frame_truth(reference, n)
        for name, gate in (
            ("piano_upper", None),
            ("piano_upper_adapted_gate", forecasts["adapted"][0] > 0),
        ):
            sham[name] = {**row, "counts": frame_counts(at_zero, piano_sham(at_zero, gate))}
        for ms in SHIFTS:
            shifted = {
                coherent: (
                    at_zero if ms == 0 else frame_truth(reference, n, ms, ms if coherent else 0)
                )
                for coherent in (True, False)
            }
            for k, (pitch, notes) in forecasts.items():
                events = event_counts(reference.voice, notes, ms)
                for coherent, truth in shifted.items():
                    timings[_sensitivity_label(coherent, ms)][k].append(
                        {**row, "counts": frame_counts(truth, pitch) | events}
                    )
    return timings, sham


def _verify_recount(rows, published):
    for k in METHODS:
        observed = {r["wave"]: r["counts"] for r in rows[k]}
        original = {r["wave"]: r["counts"] for r in published["recordings"][k]}
        if set(observed) != set(original):
            raise ValueError("Original grade support changed")
        for key, counts in original.items():
            if any(observed[key].get(field) != v for field, v in counts.items()):
                raise ValueError(f"Original grade count did not reproduce for {k} {key}")


def run(output=OUTPUT):
    forecasts, pairs, published = verified_panel()
    timing, shams = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for row in pairs:
        reference = Reference.load(ANSWERS / "csv" / (row["notes"] + ".csv"))
        shifts, sham = _counts_at(forecasts[row["wave"]], row, reference)
        for key, readers in shifts.items():
            for reader, results in readers.items():
                timing[key][reader].extend(results)
        for k, result in sham.items():
            shams[k].append(result)
    _verify_recount(timing["shared/+0"], published)
    results = {
        key: {k: panel_summary(rows) for k, rows in runs.items()} for key, runs in timing.items()
    }
    sham_results = {k: panel_summary(rows) for k, rows in shams.items()}
    base = results["shared/+0"]
    shift_metrics = ("pitch_f1", "non_unison_pitch_f1", "attack_f1", "strict_f1", "hold_f1")
    report = {
        "status": "post hoc evaluation of the first forecasts",
        "sources": {
            "prediction": FORECAST_SEAL,
            "answers": LABEL_SEAL,
            "published_grade": GRADE_SHA256,
            "analysis_source": file_sha256(Path(__file__)),
        },
        "bootstrap": {
            "draws": BOOTSTRAP,
            "seed": SEED,
            "unit": "song, both renditions pooled first",
        },
        "adapted_minus_controls": {
            k: paired(base["adapted"], base[k]) for k in METHODS if k != "adapted"
        },
        "single_training_controls_minus_single": {
            k: paired(base[k], base["single"]) for k in ("cold", "noctc", "nopiano")
        },
        "adapted_minus_shams": {k: paired(base["adapted"], r) for k, r in sham_results.items()},
        "baseline": base,
        "shams": sham_results,
        "sensitivity": results,
        "sensitivity_adapted_minus_controls": {
            direction: {
                k: paired(m["adapted"], m[k], metrics=shift_metrics)
                for k in METHODS
                if k != "adapted"
            }
            for direction, m in results.items()
        },
        "recording_counts": timing,
    }
    write_report(output, report)
    print("Sensitivity report", output, file_sha256(output))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
