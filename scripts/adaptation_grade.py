"""Offline evaluation of the sealed first pass and optional boundary sensitivity run."""

import csv
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import soundfile as sf
from lxml import etree
from scipy.signal import correlate

from edition.check import schema
from experiments.adaptation import MODES, digest, dump
from orchestra.grade import counts, summarize
from strings.adaptation import ARMS

from .adaptation_recovery import EXTRA
from .adaptation_round import (
    PANEL,
    ROOT,
    SOURCE,
    check_audio,
    items,
    verify_file,
    verify_predictions,
)
from .strings_grade import compare, kern, table, xml
from .strings_round import fetch

GRADING = SOURCE / "grading"
SR = 44100


def validate():
    verify_predictions()
    if EXTRA.exists():
        seal = json.loads((EXTRA / "sealed.json").read_text())
        verify_file(ROOT / "sealed.json", seal["original"])
        verify_file(Path(__file__).with_name("adaptation_recovery.py"), seal["script"])
        for f, h in seal["files"].items():
            verify_file(EXTRA / f, h)


def identifier(record):
    return Path(record["test"]["member"]).stem.split("-")[0]


def mirror(name, dest, size=None):
    revision = json.loads(PANEL.read_text())["musicnet_mirror_revision"]
    url = f"https://huggingface.co/datasets/DreamyWanderer/MusicNet/resolve/{revision}/data/train/{name}"
    options = ["--range", f"0-{size - 1}"] if size else []
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "180", *options, url, "-o", str(tmp)],
        check=True,
    )
    tmp.replace(dest)


def get_labels(record):
    for k in ("reference", "fit_reference"):
        entry = record[k]
        fetch(entry, GRADING / Path(entry["member"]).name)
    name = identifier(record)
    dest = GRADING / (name + ".csv")
    if not dest.exists():
        mirror(dest.name, dest)
    return digest(dest)


def fetch_all():
    validate()
    GRADING.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(get_labels, items()))


def locate(x, y):
    """Locate a mono excerpt by its waveform, independent of every annotation."""
    if len(x) < len(y) or x.ndim != 1 or y.ndim != 1:
        raise ValueError("Expected a complete mono excerpt")
    idx = int(abs(correlate(x, y, mode="valid", method="fft")).argmax())
    r = np.corrcoef(x[idx : idx + len(y)], y)[0, 1]
    return idx, float(r)


def overlap(train, test):
    """Check all full one-second calibration windows for near-duplicate test audio."""
    peaks = []
    energy = np.r_[0.0, np.cumsum(test.astype(float) ** 2)]
    norm = np.sqrt(np.maximum(0, energy[SR:] - energy[:-SR]))
    for start in range(0, len(train) - SR + 1, SR):
        y = train[start : start + SR]
        den = np.linalg.norm(y) * norm
        peaks.append(
            np.max(abs(correlate(test, y, mode="valid", method="fft")) / np.maximum(den, 1e-6))
        )
    return float(max(peaks))


def alignment(record):
    name = identifier(record)
    y, sr = sf.read(check_audio(record["test"]), dtype="float32")
    fit, rate = sf.read(check_audio(record["fit"]), dtype="float32")
    if sr != SR or rate != SR:
        raise ValueError("Unexpected sample rate")
    peak = overlap(fit, y)
    if peak >= 0.98:
        raise ValueError(f"Possible calibration overlap {name}")
    prefix = SOURCE / "musicnet" / (name + ".prefix")
    for secs in range(30, 331, 60):
        size = record["test"]["bytes"] + SR * 4 * secs
        if not prefix.exists() or prefix.stat().st_size < size:
            mirror(name + ".wav", prefix, size)
        x, full_sr = sf.read(prefix, dtype="float32")
        if full_sr != sr:
            raise ValueError("MusicNet sample rate differs")
        k, r = locate(x, y)
        if abs(r) >= 0.98:
            return {"start": k, "frames": len(y), "correlation": r, "max_overlap": peak}
    raise ValueError(f"Unmatched waveform {name}")


def timed(path, match):
    start = match["start"]
    with path.open() as inp:
        rows = [
            (
                int(r["start_time"]) - start,
                int(r["end_time"]) - start,
                int(r["note"]),
                int(r["instrument"]),
            )
            for r in csv.DictReader(inp)
        ]
    return np.array(
        [(a / SR, b / SR, p, i) for a, b, p, i in rows if 0 <= a < match["frames"]]
    ).reshape(-1, 4)


def groups(ref, fit):
    def context(score):
        events = [n for staff in score.values() for n in staff["notes"]]
        return {
            t: frozenset(n[2] % 12 for n in events if n[0] <= t < n[0] + n[1])
            for t in {n[0] for n in events}
        }

    known = set(context(fit).values())
    chords = context(ref)
    bins = {
        s: Counter()
        for s in ("repeated", "inside", "outside", "no_support", "new_context", "new_signature")
    }
    for part, staff in ref.items():
        pitches = {n[2] for n in fit[part]["notes"]}
        signatures = {bar[1] for bar in fit[part]["bars"]}
        for t, d, p, _, m, o in staff["notes"]:
            key = (part, m, o, d, p)
            if not pitches:
                group = "no_support"
            elif p in pitches:
                group = "repeated"
            elif min(pitches) < p < max(pitches):
                group = "inside"
            else:
                group = "outside"
            bins[group][key] += 1
            if chords[t] not in known:
                bins["new_context"][key] += 1
            if staff["bars"][m][1] not in signatures:
                bins["new_signature"][key] += 1
    return bins


def assess(out, ref, events, staff, baseline, times, bins):
    # Written comparison of exported events after merging ties. Empty predictions
    # keep the entire reference in the denominator, even after a software failure.
    if out:
        report = compare(ref, out)
    else:
        from .strings_grade import empty

        track = empty()
        track["bars"] = [("", None, F(0))]
        report = compare(ref, {"Missing": track})
    report = {
        k: report[k]
        for k in (
            "written_part",
            "written",
            "absolute_part",
            "spelling_part",
            "same_grid",
            "graces",
            "strict",
            "reference",
            "estimate",
        )
    }
    pred = table(out, (4, 5, 1, 2))
    report["groups"] = {s: [(v & pred).total(), v.total()] for s, v in bins.items()}
    codes = {"Violin": 41, "Viola": 42, "Cello": 43}
    audio = np.array(
        [(n[1], n[2], n[3], codes[p.split()[0]]) for n, p in zip(events, staff, strict=True)]
    ).reshape(-1, 4)
    for mode, sec in [("pitch", False), ("family", True)]:
        report[mode] = summarize(counts(times, audio, tol=0.1, section=sec))
    report["changed"] = sum(a != b for a, b in zip(staff, baseline, strict=True))
    report["violin_swaps"] = sum(
        {a, b} == {"Violin I", "Violin II"} for a, b in zip(staff, baseline, strict=True)
    )
    return report


def grade_record(folder, ref, times, bins, validator):
    run = json.loads((folder / "run.json").read_text())
    output = {}
    for mode in MODES:
        arms = run.get("modes", {}).get(mode, {}).get("arms", {})
        events = (
            json.loads((folder / mode / "candidates.json").read_text())["events"] if arms else []
        )
        row = output[mode] = {}
        for arm in ARMS:
            out, staff, baseline = {}, [], []
            if arms:
                path = folder / mode / (arm + ".musicxml")
                validator.assertValid(etree.parse(str(path)))
                out = xml(path)
                config = arms[arm]
                staff = [config["parts"][k] for k in config["assignment"]]
                baseline = [arms["shared"]["parts"][k] for k in arms["shared"]["assignment"]]
                ledger = Counter(
                    (p, F(str(n[4])) / 12, n[3]) for p, n in zip(staff, events, strict=True)
                )
                if ledger != table(out, (0, 2)):
                    raise ValueError(f"Export disagrees with ledger {path}")
            result = assess(out, ref, events, staff, baseline, times, bins)
            if arms:
                result["audio_loss"] = {
                    k: config[k] for k in ("phase", "dry", "profile_mae_db", "profile_notes")
                }
            else:
                result["failure"] = run["failure"]
            row[arm] = result
    return output


def paired(a, b):
    diff = np.subtract(a, b)
    sample = np.random.default_rng(20261212).choice(diff, (10000, len(diff))).mean(axis=1)
    return {
        "delta": diff.mean(),
        "interval": np.quantile(sample, [0.025, 0.975]).tolist(),
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
    }


def aggregate(rows):
    summary = {}
    values = {}
    for arm in ARMS:
        subset = [r[arm] for r in rows]
        result = summary[arm] = {}
        for metric in (
            "written_part",
            "written",
            "absolute_part",
            "spelling_part",
            "graces",
            "pitch",
            "family",
        ):
            data = [r[metric] for r in subset]
            result[metric] = summarize(
                [
                    sum(d[key] for d in data)
                    for key in (
                        "correct",
                        "predicted",
                        "reference" if metric in ("pitch", "family") else "expected",
                    )
                ]
            )
            result[metric]["macro"] = np.mean([d["f1"] for d in data])
        values[arm] = [r["written_part"]["f1"] for r in subset]
        for k in ("changed", "violin_swaps", "same_grid", "strict"):
            result[k] = sum(r[k] for r in subset)
        result["groups"] = {
            k: np.sum([r["groups"][k] for r in subset], axis=0).tolist()
            for k in subset[0]["groups"]
        }
        errs = [r["audio_loss"] for r in subset if "audio_loss" in r]
        if errs:
            result["loss"] = {
                f"{m}_{k}": np.mean([e[m][k] for e in errs])
                for m in ("phase", "dry")
                for k in ("pcm", "spectrum")
            }
            shape = [e["profile_mae_db"] for e in errs if e["profile_mae_db"] is not None]
            result["loss"].update(n=len(errs), profile_mae_db=np.mean(shape) if shape else None)
    return {
        "models": summary,
        "same_minus": {k: paired(values["same"], v) for k, v in values.items() if k != "same"},
    }


def main():
    hashes = fetch_all()
    validator = schema()
    entries = []
    for i, record in enumerate(items()):
        match = alignment(record)
        times = timed(GRADING / (identifier(record) + ".csv"), match)
        ref, fit = [
            kern(GRADING / Path(record[k]["member"]).name, panel=True)
            for k in ("reference", "fit_reference")
        ]
        bins = groups(ref, fit)
        info = {
            "work": record["work"],
            "alignment": match,
            "csv_sha256": hashes[i],
            "clipped_ties": sum(
                t.get("clipped_tie", False) for score in (ref, fit) for t in score.values()
            ),
        }
        info["first"] = grade_record(ROOT / "predictions" / str(i), ref, times, bins, validator)
        if (EXTRA / str(i)).exists():
            info["recovery"] = grade_record(EXTRA / str(i), ref, times, bins, validator)
        entries.append(info)
        print(
            i,
            record["work"],
            [info["first"]["roster"][a]["written_part"]["correct"] for a in ARMS],
            flush=True,
        )
    results = {"seal": digest(ROOT / "sealed.json"), "entries": entries}
    for mode in MODES:
        results[mode] = aggregate([e["first"][mode] for e in entries])
        if EXTRA.exists():
            results[mode + "_sensitivity"] = aggregate(
                [e.get("recovery", e["first"])[mode] for e in entries]
            )
    dump(ROOT / "results.json", results)


if __name__ == "__main__":
    main()
